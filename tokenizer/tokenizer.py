# tokenizer/tokenizer.py
"""
Custom BPE Tokenizer Implementation

This module provides a production-ready BPE (Byte Pair Encoding) tokenizer class
for Arabic text processing. It supports encoding, decoding, and saving/loading
tokenizers with special token handling.
"""

# Import json module for saving and loading tokenizer configurations and vocabularies
import json

# Import Path class from pathlib for cross-platform path handling
from pathlib import Path

# Import type hints for better code documentation and IDE support
# List: For lists of items
# Union: For values that can be one of several types
# Dict: For dictionary type hints
# Tuple: For tuple type hints
from typing import List, Union, Dict, Tuple


class CustomBPETokenizer:
    """
    Production-ready BPE Tokenizer with:
    - Token-to-ID mapping: Converts text to integer token IDs
    - Special tokens support: UNK, PAD, BOS, EOS for handling edge cases
    - Save/Load functionality: Persist tokenizers to disk and reload them
    - Unknown token handling: Gracefully handles out-of-vocabulary words
    """
    
    # ========================================================================
    # Class Constants: Special Tokens
    # ========================================================================
    
    # Unknown token: Used when encountering words/tokens not in vocabulary
    # This is essential for handling out-of-vocabulary words gracefully
    UNK_TOKEN = "[UNK]"
    
    # Padding token: Used for batch processing to make sequences same length
    # Needed when processing multiple texts together in batches
    PAD_TOKEN = "[PAD]"
    
    # Beginning of sentence token: Marks the start of a text sequence
    # Useful for models that need to know where sentences begin
    BOS_TOKEN = "[BOS]"  # Beginning of sentence
    
    # End of sentence token: Marks the end of a text sequence
    # Useful for models that need to know where sentences end
    EOS_TOKEN = "[EOS]"  # End of sentence
    
    # Note: Whitespace is treated as a separator outside the BPE algorithm.
    # The tokenizer does not use an explicit space token; merges are applied
    # within words only (spaces are handled by splitting prior to encoding).
    
    # ========================================================================
    # Initialization
    # ========================================================================
    
    def __init__(self, vocab: Dict[str, int] = None, merges: List[Tuple[str, str]] = None):
        """
        Initialize tokenizer with vocabulary and merge rules.
        
        This constructor sets up the tokenizer with a vocabulary mapping and
        BPE merge rules. It also creates reverse mappings for efficient decoding
        and ensures special tokens are present.
        
        Args:
            vocab: Dictionary mapping token strings to integer IDs
                  Example: {'س': 10, 'لام': 15, '[UNK]': 0, ...}
            merges: List of tuples representing BPE merge operations in order
                   Each tuple is (token1, token2) that was merged
                   Example: [('ل','ا'), ('س','لا'), ...]
        """
        # Store the vocabulary dictionary (token -> ID mapping)
        # If no vocab provided, use empty dictionary as default
        self.vocab = vocab or {}
        
        # Store the list of BPE merge operations
        # If no merges provided, use empty list as default
        self.merges = merges or []
        
        # Create reverse mapping from token IDs to token strings
        # This is needed for decoding: converting IDs back to text
        # Dictionary comprehension swaps keys and values: {id: token for token, id in vocab}
        # Example: if vocab = {'س': 10}, then id_to_token = {10: 'س'}
        self.id_to_token = {id: token for token, id in self.vocab.items()}
        
        # Create a set of merge pairs for faster lookup during encoding
        # Sets provide O(1) lookup time, much faster than checking list membership
        # This speeds up the BPE encoding process
        self.merge_pairs = set(self.merges)

        # OPTIMIZATION: Create a dictionary mapping pairs to their merge order (rank)
        # Instead of scanning the list with .index() which is O(N), 
        # we can now look up the rank in O(1).
        # We store ranks as { (token1, token2): rank_index }
        self.merge_ranks = {pair: i for i, pair in enumerate(self.merges)}
        
        # Ensure all required special tokens are present in vocabulary
        # This method adds missing special tokens with appropriate IDs
        self._ensure_special_tokens()
    
    # ========================================================================
    # Special Tokens Management
    # ========================================================================
    
    def _ensure_special_tokens(self):
        """
        Ensure all special tokens are present in vocabulary with correct IDs.
        
        Special tokens should have consistent IDs (0-4) for compatibility
        across different tokenizers. This method adds any missing special tokens
        and assigns them the appropriate default IDs if available.
        """
        # Dictionary mapping special token names to their default IDs
        # These IDs are standard in most NLP models for consistency
        special_tokens = {
            self.UNK_TOKEN: 0,    # Unknown token gets ID 0
            self.PAD_TOKEN: 1,    # Padding token gets ID 1
            self.BOS_TOKEN: 2,    # Beginning of sentence gets ID 2
            self.EOS_TOKEN: 3,    # End of sentence gets ID 3
        }
        
        # Find the maximum ID currently in the vocabulary
        # This helps us assign new IDs for tokens that don't fit in default range
        # max() on empty dictionary would raise error, so use -1 as default
        max_id = max(self.vocab.values()) if self.vocab else -1
        
        # Iterate through each special token and its default ID
        for token, default_id in special_tokens.items():
            # Check if this special token is missing from vocabulary
            if token not in self.vocab:
                # Use default ID if it's larger than max_id (avoids conflicts)
                # Otherwise, use next available ID after max_id
                new_id = default_id if default_id > max_id else max_id + 1
                
                # Add the special token to vocabulary with assigned ID
                self.vocab[token] = new_id
                
                # Add the reverse mapping (ID -> token) for decoding
                self.id_to_token[new_id] = token
                
                # Update max_id to include the newly added token
                max_id = max(max_id, new_id)
    
    # ========================================================================
    # Word-Level Encoding
    # ========================================================================
    
    def encode_word(self, word: str) -> List[str]:
        """
        Encode a single word using BPE merge rules (OPTIMIZED).
        
        This method applies BPE merges iteratively to a word, starting from
        character-level tokens and merging pairs according to the rank
        learned during training.
        
        Args:
            word: Input word string to encode
            
        Returns:
            List of token strings after applying BPE merges
        """
        if not word:
            return []
        
        # Start with individual characters
        tokens = list(word)
        
        # Optimization: Use a while loop that always picks the best (lowest rank)
        # merge across the entire word in each pass.
        while len(tokens) >= 2:
            # Find all possible pairs in current sequence
            pairs = [(tokens[i], tokens[i+1]) for i in range(len(tokens)-1)]
            
            # Find the pair with the lowest rank (highest priority) in our learned merges
            # We use float('inf') for pairs not in our merge rules.
            best_pair = min(pairs, key=lambda p: self.merge_ranks.get(p, float('inf')))
            
            # If the best pair's rank is infinity, it means no more merges are possible
            if best_pair not in self.merge_ranks:
                break
                
            # Perform the merge: replace all occurrences of 'best_pair' in this word
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens)-1 and (tokens[i], tokens[i+1]) == best_pair:
                    new_tokens.append(tokens[i] + tokens[i+1])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
            
        return tokens
    
    # ========================================================================
    # Token ID Conversion
    # ========================================================================
    
    def _tokens_to_ids(self, tokens: List[str]) -> List[int]:
        """
        Convert a list of token strings to their corresponding integer IDs.
        
        This helper method maps token strings to IDs from the vocabulary.
        If a token is not in vocabulary, it uses the UNK token ID instead.
        
        Args:
            tokens: List of token strings to convert
            
        Returns:
            List of integer token IDs
        """
        # Initialize empty list to store token IDs
        ids = []
        
        # Get the UNK token ID to use for unknown tokens
        # .get() returns 0 as default if UNK_TOKEN not found (shouldn't happen after _ensure_special_tokens)
        unk_id = self.vocab.get(self.UNK_TOKEN, 0)
        
        # Iterate through each token string
        for token in tokens:
            # Look up the token ID in vocabulary
            # .get() returns unk_id if token not found (handles unknown tokens)
            token_id = self.vocab.get(token, unk_id)
            
            # Append the token ID to the result list
            ids.append(token_id)
        
        # Return the list of token IDs
        return ids
    
    # ========================================================================
    # Text Encoding
    # ========================================================================
    
    def encode(self, text: str, add_special_tokens: bool = False, 
               return_tokens: bool = False) -> Union[List[int], Tuple[List[int], List[str]]]:
        """
        Encode text into token IDs using BPE.
        
        This is the main encoding method that processes full text, splits it into
        words, encodes each word using BPE, and optionally adds special tokens.
        
        Args:
            text: Input text string to encode
            add_special_tokens: If True, add [BOS] at start and [EOS] at end
            return_tokens: If True, return both IDs and token strings (for debugging)
            
        Returns:
            If return_tokens=False: List of token IDs
            If return_tokens=True: Tuple of (token_IDs, token_strings)
        """
        # Handle empty or whitespace-only text
        if not text or not text.strip():
            # Prepare empty result based on return_tokens flag
            result = [] if not return_tokens else ([], [])
            
            # If special tokens requested, handle empty text with special tokens
            if add_special_tokens:
                # Get IDs for BOS and EOS tokens
                bos_id = self.vocab.get(self.BOS_TOKEN)
                eos_id = self.vocab.get(self.EOS_TOKEN)
                
                # If return_tokens is True, return both IDs and token strings
                if return_tokens:
                    # Initialize list for token strings
                    tokens = []
                    # Add BOS token if it exists in vocabulary
                    if bos_id is not None:
                        tokens.append(self.BOS_TOKEN)
                    # Add EOS token if it exists in vocabulary
                    if eos_id is not None:
                        tokens.append(self.EOS_TOKEN)
                    # Convert token strings to IDs
                    ids = self._tokens_to_ids(tokens)
                    # Return both IDs and token strings
                    return ids, tokens
                else:
                    # If return_tokens is False, only return IDs
                    # Initialize list for token strings
                    tokens = []
                    # Add BOS token if it exists in vocabulary
                    if bos_id is not None:
                        tokens.append(self.BOS_TOKEN)
                    # Add EOS token if it exists in vocabulary
                    if eos_id is not None:
                        tokens.append(self.EOS_TOKEN)
                    # Convert and return only IDs
                    return self._tokens_to_ids(tokens)
            # Return empty result if no special tokens requested
            return result
        
        # Split text into words using whitespace as delimiter and encode each
        # word independently. Whitespace is not represented as a token.
        tokens = []
        words = text.split()
        for word in words:
            word_tokens = self.encode_word(word)
            tokens.extend(word_tokens)
        
        # Add special tokens at the beginning and/or end if requested
        if add_special_tokens:
            # Get IDs for BOS and EOS tokens (check if they exist)
            bos_id = self.vocab.get(self.BOS_TOKEN)
            eos_id = self.vocab.get(self.EOS_TOKEN)
            
            # Add BOS token at the beginning if it exists in vocabulary
            if bos_id is not None:
                tokens = [self.BOS_TOKEN] + tokens  # Prepend BOS token
            
            # Add EOS token at the end if it exists in vocabulary
            if eos_id is not None:
                tokens = tokens + [self.EOS_TOKEN]  # Append EOS token
        
        # Convert token strings to integer IDs using vocabulary mapping
        token_ids = self._tokens_to_ids(tokens)
        
        # Return results based on return_tokens flag
        if return_tokens:
            # If return_tokens is True, return both IDs and token strings
            # This is useful for debugging and understanding tokenization
            return token_ids, tokens
        # Otherwise, return only the token IDs
        return token_ids
    
    # ========================================================================
    # Text Decoding
    # ========================================================================
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs back to text string.
        
        This method converts a list of token IDs back into readable text by
        looking up each ID in the vocabulary and joining the tokens together.
        
        Args:
            token_ids: List of integer token IDs to decode
            skip_special_tokens: If True, skip special tokens (UNK, PAD, BOS, EOS) in output
                                If False, include them in decoded text
            
        Returns:
            Decoded text string
        """
        # Initialize list to store token strings
        tokens = []
        
        # Iterate through each token ID in the input list
        for token_id in token_ids:
            # Look up the token string corresponding to this ID
            # .get() returns UNK_TOKEN if ID not found (handles invalid IDs)
            token = self.id_to_token.get(token_id, self.UNK_TOKEN)
            
            # Skip special tokens if requested (default behavior)
            if skip_special_tokens:
                # Check if current token is a special token that should be skipped
                if token in [self.UNK_TOKEN, self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]:
                    # Skip this token and continue to next iteration
                    continue
            
            # Add the token string to the list (if not skipped)
            tokens.append(token)
        
        # Join all tokens into a single string
        # "".join() concatenates tokens without any separator
        # Space tokens are preserved as actual spaces during concatenation
        # This handles both space tokens and regular token concatenation correctly
        text = "".join(tokens)
        
        # Return the decoded text string
        return text
    
    # ========================================================================
    # Vocabulary Information
    # ========================================================================
    
    def get_vocab_size(self) -> int:
        """
        Get the size of the vocabulary (number of unique tokens).
        
        Returns:
            Integer representing the number of tokens in vocabulary
        """
        # Return the number of entries in the vocabulary dictionary
        # This gives the total vocabulary size including special tokens, characters, and BPE merges
        return len(self.vocab)
    
    # ========================================================================
    # Save/Load Functionality
    # ========================================================================
    
    def save(self, save_directory: Union[str, Path]):
        """
        Save tokenizer to disk for later use.
        
        This method saves the vocabulary, merge rules, and configuration to files
        so the tokenizer can be loaded later without retraining.
        
        Files created:
        - vocab.json: Vocabulary mapping (token -> ID)
        - merges.txt: BPE merge rules (one pair per line)
        - tokenizer_config.json: Configuration and metadata
        
        Args:
            save_directory: Directory path (string or Path object) where to save files
        """
        # Convert input to Path object if it's a string
        # This ensures consistent path handling regardless of input type
        save_directory = Path(save_directory)
        
        # Create the directory if it doesn't exist
        # mkdir() creates the directory
        # parents=True creates parent directories if needed (e.g., "models/tokenizer")
        # exist_ok=True prevents errors if directory already exists
        save_directory.mkdir(parents=True, exist_ok=True)
        
        # Save vocabulary dictionary to JSON file
        vocab_path = save_directory / "vocab.json"
        # Open file in write mode with UTF-8 encoding (needed for Arabic characters)
        with open(vocab_path, "w", encoding="utf-8") as f:
            # Write vocabulary as JSON with pretty formatting
            # ensure_ascii=False preserves non-ASCII characters (Arabic, etc.)
            # indent=2 adds indentation for human-readable formatting
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)
        
        # Save BPE merge rules to text file
        merges_path = save_directory / "merges.txt"
        # Open file in write mode with UTF-8 encoding
        with open(merges_path, "w", encoding="utf-8") as f:
            # Write each merge pair on a separate line
            # Format: "token1 token2\n" for each merge operation
            for pair in self.merges:
                # Write pair as two tokens separated by space, followed by newline
                f.write(f"{pair[0]} {pair[1]}\n")
        
        # Create configuration dictionary with metadata
        config = {
            "vocab_size": len(self.vocab),  # Total vocabulary size
            "merges_count": len(self.merges),  # Number of BPE merge operations
            "special_tokens": {  # Special token definitions
                "unk_token": self.UNK_TOKEN,  # Unknown token string
                "pad_token": self.PAD_TOKEN,  # Padding token string
                "bos_token": self.BOS_TOKEN,  # Beginning of sentence token
                "eos_token": self.EOS_TOKEN,  # End of sentence token
            }
        }
        
        # Save configuration to JSON file
        config_path = save_directory / "tokenizer_config.json"
        # Open file in write mode with UTF-8 encoding
        with open(config_path, "w", encoding="utf-8") as f:
            # Write configuration as JSON with pretty formatting
            # ensure_ascii=False preserves special characters
            # indent=2 adds indentation for readability
            json.dump(config, f, ensure_ascii=False, indent=2)
        
        # Print confirmation message with save location
        print(f"Tokenizer saved to {save_directory}")
    
    @classmethod
    def load(cls, load_directory: Union[str, Path]) -> 'CustomBPETokenizer':
        """
        Load a tokenizer from disk that was previously saved.
        
        This is a class method (can be called on the class itself, not an instance).
        It reads the saved files and reconstructs a tokenizer instance.
        
        Files expected:
        - vocab.json: Vocabulary mapping
        - merges.txt: BPE merge rules (optional, will use empty list if missing)
        - tokenizer_config.json: Not required, but may be useful for reference
        
        Args:
            load_directory: Directory path (string or Path) containing saved tokenizer files
            
        Returns:
            CustomBPETokenizer instance loaded from files
        """
        # Convert input to Path object if it's a string
        load_directory = Path(load_directory)
        
        # Load vocabulary from JSON file
        vocab_path = load_directory / "vocab.json"
        # Open file in read mode with UTF-8 encoding
        with open(vocab_path, "r", encoding="utf-8") as f:
            # Load vocabulary dictionary from JSON
            # json.load() parses the JSON and returns a Python dictionary
            vocab = json.load(f)
        
        # Load BPE merge rules from text file
        merges_path = load_directory / "merges.txt"
        # Initialize empty list for merges (in case file doesn't exist)
        merges = []
        
        # Check if merges file exists before trying to read it
        if merges_path.exists():
            # Open file in read mode with UTF-8 encoding
            with open(merges_path, "r", encoding="utf-8") as f:
                # Read file line by line
                for line in f:
                    # Remove leading/trailing whitespace from line
                    line = line.strip()
                    # Skip empty lines
                    if line:
                        # Split line by whitespace to get the two tokens
                        parts = line.split()
                        # Only process lines with exactly two tokens (valid merge pair)
                        if len(parts) == 2:
                            # Add tuple of (token1, token2) to merges list
                            merges.append((parts[0], parts[1]))
        
        # Create a new tokenizer instance using loaded vocabulary and merges
        # cls refers to the class (CustomBPETokenizer), allowing this to work as class method
        tokenizer = cls(vocab=vocab, merges=merges)
        
        # Print confirmation message with load location
        print(f"Tokenizer loaded from {load_directory}")
        
        # Return the loaded tokenizer instance
        return tokenizer
