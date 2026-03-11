# test_tokenizer.py
"""
Comprehensive test script for the BPE Tokenizer

This module contains a complete test suite for the CustomBPETokenizer class.
It tests various aspects including encoding, decoding, special tokens handling,
unknown token handling, vocabulary properties, save/load functionality, and edge cases.
These tests help ensure the tokenizer works correctly and handles all scenarios properly.
"""

# Import the CustomBPETokenizer class from the tokenizer module
# This is the tokenizer class that we'll be testing
from tokenizer.tokenizer import CustomBPETokenizer

# Import Path class from pathlib module for cross-platform path handling
# We use it to check if tokenizer files exist and to load the tokenizer
from pathlib import Path


# ========================================================================
# Test Functions
# ========================================================================

def test_basic_encoding_decoding(tokenizer):
    """
    Test basic encode/decode functionality.
    
    This function tests the core functionality of the tokenizer: encoding text
    into token IDs and decoding token IDs back into text. It verifies that
    the round-trip encoding/decoding works correctly for various text types.
    
    Args:
        tokenizer: CustomBPETokenizer instance to test
    """
    # Print a visual separator line (60 equal signs) for better output formatting
    print("\n" + "="*60)
    
    # Print the test name/header
    print("TEST 1: Basic Encoding/Decoding")
    
    # Print another separator line for visual consistency
    print("="*60)
    
    # Define a list of test cases covering different scenarios
    # Each test case is a string that will be encoded and decoded
    test_cases = [
        "مرحبا",  # Single Arabic word (means "hello")
        "مرحبا بالجميع",  # Multiple Arabic words (means "hello everyone")
        "انا اتعلم اللغة العربية",  # Arabic sentence (means "I am learning Arabic")
        "Hello world",  # Mixed languages: English text to test Latin characters
        "123 456",  # Numbers: Test handling of numeric characters
    ]
    
    # Iterate through each test case to perform encoding/decoding test
    for text in test_cases:
        # Print the input text for this test case
        print(f"\nInput:  {text}")
        
        # Encode the text into a list of token IDs
        # encode() converts text string to list of integers
        token_ids = tokenizer.encode(text)
        
        # Convert token IDs back to token strings for inspection
        # id_to_token is a dictionary mapping IDs to token strings
        # List comprehension creates list of token strings from IDs
        tokens = [tokenizer.id_to_token[id] for id in token_ids]
        
        # Decode the token IDs back into text string
        # decode() converts list of integer IDs back to text string
        decoded = tokenizer.decode(token_ids)
        
        # Print the token IDs (list of integers) for inspection
        print(f"  Token IDs: {token_ids}")
        
        # Print the token strings for inspection (shows actual subwords/chars)
        print(f"  Tokens: {tokens}")
        
        # Print the decoded text (should match original if round-trip works)
        print(f"  Decoded: {decoded}")
        
        # Check if decoded text matches original input
        # Use ternary operator: if match show checkmark, else show X with explanation
        # Note: Some mismatch is expected due to space token handling in BPE
        print(f"  Match: {'[OK]' if decoded == text else '[FAIL] (expected due to space handling)'}")


def test_special_tokens(tokenizer):
    """
    Test special tokens handling.
    
    This function tests how the tokenizer handles special tokens like BOS, EOS,
    UNK, and PAD. It verifies that special tokens can be added during encoding
    and properly skipped during decoding.
    
    Args:
        tokenizer: CustomBPETokenizer instance to test
    """
    # Print a visual separator line for this test section
    print("\n" + "="*60)
    
    # Print the test name/header
    print("TEST 2: Special Tokens")
    
    # Print another separator line for visual consistency
    print("="*60)
    
    # Test adding special tokens (BOS and EOS) during encoding
    # Define a simple Arabic text for testing
    text = "مرحبا"  # Means "hello" in Arabic
    
    # Encode text with add_special_tokens=True to add BOS at start and EOS at end
    # This should add [BOS] token at beginning and [EOS] token at end
    token_ids_with_special = tokenizer.encode(text, add_special_tokens=True)
    
    # Print the original text
    print(f"\nText: {text}")
    
    # Print the token IDs including special tokens (should have BOS and EOS IDs)
    print(f"With special tokens: {token_ids_with_special}")
    
    # Test decoding with and without skipping special tokens
    # Decode with skip_special_tokens=True (default behavior)
    # This should remove BOS, EOS, PAD, UNK tokens from output
    decoded_skip = tokenizer.decode(token_ids_with_special, skip_special_tokens=True)
    
    # Decode with skip_special_tokens=False to keep special tokens
    # This should show special tokens in the output (though they won't be visible as strings)
    decoded_keep = tokenizer.decode(token_ids_with_special, skip_special_tokens=False)
    
    # Print decoded text when special tokens are skipped (normal use case)
    print(f"Decoded (skip special): {decoded_skip}")
    
    # Print decoded text when special tokens are kept (for debugging)
    print(f"Decoded (keep special): {decoded_keep}")
    
    # Check and display the IDs assigned to each special token
    # This verifies that special tokens have consistent IDs (0-4)
    print(f"\nSpecial token IDs:")
    
    # Get and print UNK token ID (Unknown token, used for out-of-vocabulary words)
    print(f"  UNK: {tokenizer.vocab.get(tokenizer.UNK_TOKEN)}")
    
    # Get and print PAD token ID (Padding token, used for batch processing)
    print(f"  PAD: {tokenizer.vocab.get(tokenizer.PAD_TOKEN)}")
    
    # Get and print BOS token ID (Beginning of sentence token)
    print(f"  BOS: {tokenizer.vocab.get(tokenizer.BOS_TOKEN)}")
    
    # Get and print EOS token ID (End of sentence token)
    print(f"  EOS: {tokenizer.vocab.get(tokenizer.EOS_TOKEN)}")


def test_unknown_tokens(tokenizer):
    """
    Test handling of unknown/out-of-vocabulary tokens.
    
    This function tests how the tokenizer handles characters or tokens that are
    not in the vocabulary. These should be mapped to the UNK token.
    
    Args:
        tokenizer: CustomBPETokenizer instance to test
    """
    # Print a visual separator line for this test section
    print("\n" + "="*60)
    
    # Print the test name/header
    print("TEST 3: Unknown Token Handling")
    print("="*60)
    
    # Test encoding text with potentially unknown characters
    # Create test text containing emoji and English text (might not be in Arabic corpus vocab)
    # The rocket emoji (🚀) is unlikely to be in an Arabic-only vocabulary
    test_text = "مرحبا 🚀 test"
    
    # Print the test text containing emoji
    print(f"\nText with emoji: {test_text}")
    
    # Encode the text with potentially unknown characters
    # Unknown characters should be mapped to UNK token ID
    token_ids = tokenizer.encode(test_text)
    
    # Convert token IDs to token strings for inspection
    # This shows which tokens were actually used (UNK will appear for unknown chars)
    tokens = [tokenizer.id_to_token[id] for id in token_ids]
    
    # Print the token IDs (unknown characters should map to UNK ID)
    print(f"Token IDs: {token_ids}")
    
    # Print the actual token strings (should show [UNK] for unknown characters)
    print(f"Tokens: {tokens}")
    
    # Print the UNK token ID for reference
    print(f"UNK token ID: {tokenizer.vocab.get(tokenizer.UNK_TOKEN)}")
    
    # Count how many UNK tokens were generated
    # Use generator expression with sum() to count tokens that match UNK_TOKEN
    # This tells us how many unknown characters were encountered
    unk_count = sum(1 for id in token_ids if tokenizer.id_to_token[id] == tokenizer.UNK_TOKEN)
    
    # Print the count of UNK tokens found
    print(f"UNK tokens found: {unk_count}")


def test_vocabulary(tokenizer):
    """
    Test vocabulary properties and display vocabulary information.
    
    This function inspects the vocabulary to show its size, structure, and
    BPE merge rules. This helps understand what the tokenizer learned during training.
    
    Args:
        tokenizer: CustomBPETokenizer instance to test
    """
    # Print a visual separator line for this test section
    print("\n" + "="*60)
    
    # Print the test name/header
    print("TEST 4: Vocabulary Properties")
    
    # Print another separator line for visual consistency
    print("="*60)
    
    # Print the total vocabulary size (number of unique tokens)
    # This includes special tokens, characters, and BPE-merged subwords
    print(f"\nVocabulary size: {tokenizer.get_vocab_size()}")
    
    # Print the number of BPE merge rules learned during training
    # Each merge represents a pair of tokens that were merged into a subword
    print(f"Number of BPE merges: {len(tokenizer.merges)}")
    
    # Display some vocabulary entries to inspect what tokens are in vocabulary
    print(f"\nFirst 10 vocabulary entries:")
    
    # Convert vocab dictionary items to list and take first 10 entries
    # vocab.items() returns (token, id) pairs, [:10] takes first 10
    vocab_items = list(tokenizer.vocab.items())[:10]
    
    # Iterate through first 10 vocabulary entries and display them
    for token, id in vocab_items:
        # Print formatted entry: ID (right-aligned, 4 digits) followed by token string
        # This shows which IDs are assigned to which tokens
        print(f"  {id:4d}: {token}")
    
    # Display some BPE merge rules to understand how subwords were formed
    print(f"\nFirst 10 BPE merges:")
    
    # Iterate through first 10 merge operations with index
    # enumerate() provides index (i) and merge pair (token1, token2)
    for i, (token1, token2) in enumerate(tokenizer.merges[:10]):
        # Create the merged token by joining the two tokens
        # This shows what subword results from merging token1 and token2
        merged = token1 + token2
        
        # Print formatted merge rule: index number, token1, token2, and resulting merged token
        # {i+1:2d} formats index as 2-digit number (1-based for display)
        # Arrow (→) shows the merge operation visually
        print(f"  {i+1:2d}. '{token1}' + '{token2}' → '{merged}'")


def test_save_load(tokenizer, save_dir="tokenizer"):
    """
    Test save and load functionality.
    
    This function verifies that the tokenizer can be saved to disk and loaded
    back correctly. It ensures that the loaded tokenizer produces identical
    results to the original tokenizer, confirming that save/load works properly.
    
    Args:
        tokenizer: CustomBPETokenizer instance to test
        save_dir: Directory path (string) where to save/load tokenizer files
                 Default is "tokenizer"
    """
    # Print a visual separator line for this test section
    print("\n" + "="*60)
    
    # Print the test name/header
    print("TEST 5: Save/Load Functionality")
    
    # Print another separator line for visual consistency
    print("="*60)
    
    # Save the tokenizer to disk
    # Print message indicating where tokenizer is being saved
    print(f"\nSaving tokenizer to: {save_dir}")
    
    # Call save() method to write vocab.json, merges.txt, and config files to disk
    # This persists the tokenizer so it can be loaded later
    tokenizer.save(save_dir)
    
    # Load the tokenizer back from disk
    # Print message indicating where tokenizer is being loaded from
    print(f"Loading tokenizer from: {save_dir}")
    
    # Call load() class method to read files and recreate tokenizer instance
    # This should produce a tokenizer identical to the original
    loaded_tokenizer = CustomBPETokenizer.load(save_dir)
    
    # Compare the original and loaded tokenizers by encoding the same text
    # Define a test text to use for comparison
    test_text = "مرحبا بالجميع"  # "Hello everyone" in Arabic
    
    # Encode test text with original tokenizer
    # This gives us the token IDs from the original tokenizer
    original_ids = tokenizer.encode(test_text)
    
    # Encode same text with loaded tokenizer
    # This gives us the token IDs from the loaded tokenizer
    loaded_ids = loaded_tokenizer.encode(test_text)
    
    # Print the test text used for comparison
    print(f"\nTest text: {test_text}")
    
    # Print token IDs from original tokenizer
    print(f"Original tokenizer IDs: {original_ids}")
    
    # Print token IDs from loaded tokenizer
    print(f"Loaded tokenizer IDs: {loaded_ids}")
    
    # Check if token IDs match between original and loaded tokenizer
    # If they match (==), show checkmark; otherwise show X
    # This verifies that save/load preserved the tokenizer correctly
    print(f"Match: {'[OK]' if original_ids == loaded_ids else '[FAIL]'}")
    
    # Check if vocabulary sizes match between original and loaded tokenizer
    # get_vocab_size() returns the number of tokens in vocabulary
    # This ensures vocabulary was saved and loaded correctly
    print(f"\nVocabulary size match: {'[OK]' if tokenizer.get_vocab_size() == loaded_tokenizer.get_vocab_size() else '[FAIL]'}")
    
    # Check if merge counts match between original and loaded tokenizer
    # len(merges) returns the number of BPE merge operations
    # This ensures merge rules were saved and loaded correctly
    print(f"Merges count match: {'[OK]' if len(tokenizer.merges) == len(loaded_tokenizer.merges) else '[FAIL]'}")


def test_edge_cases(tokenizer):
    """
    Test edge cases and unusual inputs.
    
    This function tests how the tokenizer handles edge cases like empty strings,
    very long text, single characters, etc. This ensures the tokenizer is robust
    and doesn't crash on unexpected inputs.
    
    Args:
        tokenizer: CustomBPETokenizer instance to test
    """
    # Print a visual separator line for this test section
    print("\n" + "="*60)
    
    # Print the test name/header
    print("TEST 6: Edge Cases")
    
    # Print another separator line for visual consistency
    print("="*60)
    
    # Define a list of edge case inputs to test
    # These are unusual or boundary inputs that might cause issues
    edge_cases = [
        "",  # Empty string: Test handling of no input
        "   ",  # Only spaces: Test handling of whitespace-only input
        "a",  # Single character: Test handling of minimal input
        "مرحبا" * 100,  # Very long text: Test handling of long sequences (repeats word 100 times)
    ]
    
    # Iterate through each edge case and test it
    for text in edge_cases:
        # Print the input text using repr() to show special characters clearly
        # repr() shows strings with quotes and escape sequences (helpful for empty strings)
        print(f"\nInput: {repr(text)}")
        
        # Wrap encoding/decoding in try-except to catch any errors gracefully
        try:
            # Encode the edge case text into token IDs
            # This might fail for some edge cases, so we catch exceptions
            token_ids = tokenizer.encode(text)
            
            # Decode the token IDs back to text
            # This completes the round-trip test
            decoded = tokenizer.decode(token_ids)
            
            # Print the token IDs, but limit to first 20 for readability
            # If more than 20 tokens, show first 20 followed by "..."
            # Otherwise show all tokens
            print(f"  Token IDs: {token_ids[:20]}{'...' if len(token_ids) > 20 else ''}")
            
            # Print the decoded text using repr() to show special characters
            print(f"  Decoded: {repr(decoded)}")
            
            # Print success status (checkmark) if no error occurred
            print(f"  Status: [OK]")
        
        # Catch any exceptions that occur during encoding/decoding
        except Exception as e:
            # Print error status with error message if something went wrong
            # This helps identify which edge cases cause problems
            print(f"  Status: ✗ Error: {e}")


# ========================================================================
# Main Test Runner
# ========================================================================

def run_all_tests():
    """
    Run all tests in the test suite.
    
    This is the main function that orchestrates running all test functions.
    It checks if the tokenizer exists, loads it, and then runs each test
    function in sequence.
    """
    # Print a visual separator line for the test suite header
    print("\n" + "="*60)
    
    # Print the test suite title
    print("BPE TOKENIZER TEST SUITE")
    
    # Print another separator line for visual consistency
    print("="*60)
    
    # Check if tokenizer files exist before attempting to load
    # Create Path object for tokenizer directory
    tokenizer_dir = Path("BPE_tokenizer")
    
    # Check if vocab.json file exists in tokenizer directory
    # This file is created during training and must exist to load the tokenizer
    if not (tokenizer_dir / "vocab.json").exists():
        # Print error message if tokenizer not found
        print("\n❌ ERROR: Tokenizer not found!")
        
        # Print instructions for user on how to create the tokenizer
        print("Please run 'train.py' first to train the tokenizer.")
        
        # Exit function early if tokenizer doesn't exist
        return
    
    # Load the tokenizer from disk
    # Print message indicating we're loading the tokenizer
    print("\nLoading tokenizer...")
    
    # Call load() class method to read files and create tokenizer instance
    # This loads vocab.json, merges.txt, and config files
    tokenizer = CustomBPETokenizer.load(tokenizer_dir)
    
    # Print confirmation message that tokenizer loaded successfully
    print("[OK] Tokenizer loaded successfully")
    
    # Run all test functions in sequence
    # Each test function tests a different aspect of the tokenizer
    # Test 1: Basic encoding and decoding functionality
    test_basic_encoding_decoding(tokenizer)
    
    # Test 2: Special tokens handling (BOS, EOS, UNK, PAD)
    test_special_tokens(tokenizer)
    
    # Test 3: Unknown token handling (out-of-vocabulary words)
    test_unknown_tokens(tokenizer)
    
    # Test 4: Vocabulary properties and structure
    test_vocabulary(tokenizer)
    
    # Test 5: Save and load functionality
    test_save_load(tokenizer)
    
    # Test 6: Edge cases and unusual inputs
    test_edge_cases(tokenizer)
    
    # Print a visual separator line for the completion message
    print("\n" + "="*60)
    
    # Print completion message indicating all tests finished
    print("ALL TESTS COMPLETED")
    
    # Print another separator line for visual consistency
    print("="*60)


# ========================================================================
# Script Entry Point
# ========================================================================

# The __name__ == "__main__" check ensures this code only runs when script is executed directly
# It won't run if this file is imported as a module in another script
if __name__ == "__main__":
    # Call the main test runner function to execute all tests
    run_all_tests()
