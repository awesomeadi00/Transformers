# This script is designed to perform translation using a pre-trained transformer model.
# It loads a trained transformer model and uses it to translate sentences from the source language to the target language.
# The script can either translate a custom sentence provided as input or use a sentence from the test dataset by providing an index.
# Model: Pre-trained transformer from train.py
# Dataset: https://huggingface.co/datasets/Helsinki-NLP/opus_books

from pathlib import Path
from config import get_config, latest_weights_file_path 
from model import build_transformer
from tokenizers import Tokenizer
from datasets import load_dataset
from dataset import BilingualDataset
import torch
import sys

# This function performs the actual translation of a given sentence using the pre-trained transformer model.
# It handles both custom sentences and sentences from the test dataset (when an index is provided).
def translate(sentence: str):
    # Define the device, tokenizers, and model
    # Set up the device (GPU if available, otherwise CPU) for model inference
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    
    # Load configuration settings and initialize tokenizers for source and target languages
    config = get_config()
    tokenizer_src = Tokenizer.from_file(str(Path(config['tokenizer_file'].format(config['lang_src']))))
    tokenizer_tgt = Tokenizer.from_file(str(Path(config['tokenizer_file'].format(config['lang_tgt']))))
    
    # Build the transformer model with the same architecture used during training
    model = build_transformer(tokenizer_src.get_vocab_size(), tokenizer_tgt.get_vocab_size(), config["seq_len"], config['seq_len'], d_model=config['d_model']).to(device)

    # Load the pretrained weights from the latest saved model checkpoint
    model_filename = latest_weights_file_path(config)
    state = torch.load(model_filename)
    model.load_state_dict(state['model_state_dict'])

    # Handle different input types: if the sentence is a number, use it as an index to the test set
    label = ""
    if isinstance(sentence, int) or sentence.isdigit():
        id = int(sentence)
        # Load the entire dataset and create a BilingualDataset instance for accessing test sentences
        ds = load_dataset(f"{config['datasource']}", f"{config['lang_src']}-{config['lang_tgt']}", split='all')
        ds = BilingualDataset(ds, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'], config['seq_len'])
        sentence = ds[id]['src_text']
        label = ds[id]["tgt_text"]
    seq_len = config['seq_len']

    # Perform the translation using the model
    model.eval()  # Set model to evaluation mode
    with torch.no_grad():  # Disable gradient computation for inference
        # Preprocess the source sentence: tokenize and add special tokens (SOS, EOS, PAD)
        source = tokenizer_src.encode(sentence)
        source = torch.cat([
            torch.tensor([tokenizer_src.token_to_id('[SOS]')], dtype=torch.int64),  # Start of sequence token
            torch.tensor(source.ids, dtype=torch.int64),                           # Tokenized sentence
            torch.tensor([tokenizer_src.token_to_id('[EOS]')], dtype=torch.int64), # End of sequence token
            torch.tensor([tokenizer_src.token_to_id('[PAD]')] * (seq_len - len(source.ids) - 2), dtype=torch.int64)  # Padding tokens
        ], dim=0).to(device)
        
        # Create source mask to ignore padding tokens during attention computation
        source_mask = (source != tokenizer_src.token_to_id('[PAD]')).unsqueeze(0).unsqueeze(0).int().to(device)
        
        # Encode the source sentence using the transformer encoder
        encoder_output = model.encode(source, source_mask)

        # Initialize the decoder input with the start-of-sequence token for target language
        decoder_input = torch.empty(1, 1).fill_(tokenizer_tgt.token_to_id('[SOS]')).type_as(source).to(device)

        # Print the source sentence and target start prompt for user feedback
        if label != "":
            print(f"{'ID: ':>12}{id}") 
        print(f"{'SOURCE: ':>12}{sentence}")
        if label != "":
            print(f"{'TARGET: ':>12}{label}") 
        print(f"{'PREDICTED: ':>12}", end='')

        # Generate the translation word by word using greedy decoding
        while decoder_input.size(1) < seq_len:
            # Create causal mask for decoder to prevent attending to future tokens
            decoder_mask = torch.triu(torch.ones((1, decoder_input.size(1), decoder_input.size(1))), diagonal=1).type(torch.int).type_as(source_mask).to(device)
            
            # Decode the current sequence using the transformer decoder
            out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)

            # Project the decoder output to vocabulary space and select the most likely next token
            prob = model.project(out[:, -1])
            _, next_word = torch.max(prob, dim=1)
            
            # Append the predicted token to the decoder input sequence
            decoder_input = torch.cat([decoder_input, torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(device)], dim=1)

            # Print the translated word as it's generated (for real-time feedback)
            print(f"{tokenizer_tgt.decode([next_word.item()])}", end=' ')

            # Stop generation if we predict the end-of-sentence token
            if next_word == tokenizer_tgt.token_to_id('[EOS]'):
                break

    # Convert the final sequence of token IDs back to text and return the complete translation
    return tokenizer_tgt.decode(decoder_input[0].tolist())
    
# Main execution: read sentence from command line argument or use default sentence
# If no argument is provided, translate the default sentence "I am not a very good a student."
translate(sys.argv[1] if len(sys.argv) > 1 else "I am not a very good a student.")