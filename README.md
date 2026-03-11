# BPE Tokenizer for Arabic Hadith Corpus

This repository contains a **Byte-Pair Encoding (BPE)** tokenizer built from scratch for an
Arabic Hadith dataset. The pipeline includes data cleaning, tokenizer training,
evaluation and usage examples. The code is written in Python and is meant to be
easy to read, extend, and re-use in other projects.

Everything is implemented manually — no external tokenization libraries are
used. The artifacts (`vocab.json`, `merges.txt`, etc.) are produced by the
scripts in this folder.*

---

## Repository Structure

```
BPE/
├── hadith_data/                # raw and Arrow-format training data
│   ├── train.json
│   └── train/
│       ├── data-00000-of-00001.arrow
│       ├── dataset_info.json
│       └── state.json
├── preprocessed/
│   └── cleaned.txt             # output of cleaning step
├── tokenizer/                  # implementation of tokenizer and trainer
│   ├── __init__.py
│   ├── bpe_trainer.py          # algorithm for learning merges, vocab
│   └── tokenizer.py            # encode/decode logic
├── BPE_tokenizer/              # serialized artifacts produced by train.py
│   ├── merges.txt
│   ├── tokenizer_config.json
│   └── vocab.json
├── download_dataset.py         # utility to fetch / convert dataset (if needed)
├── run_cleaner.py             # corpus normalization pipeline
├── train.py                    # entry point to build BPE model
├── test_tokenizer.py           # simple regression tests
├── evaluate_tokenizers.py      # compare BPE against other models
└── evaluation_report.txt       # results from past runs
```

---

## Getting Started

### Prerequisites

- Python 3.8 or later
- No external dependencies; the code uses only the Python standard library.
  A `requirements.txt` file is included (currently empty) for compatibility with
  typical workflows and to record any future additions.

```bash
python -m venv .venv
.\.venv\Scripts\activate   # on Windows
pip install -r requirements.txt  # should complete immediately since file is empty
```

> No external tokenizer libraries are required; the code is self-contained. (See
> `requirements.txt` which is intentionally empty.)

### Running the Pipeline

1. **Clean / normalize the text**

   ```bash
   python run_cleaner.py
   ```

   - Source text is read from `hadith_data/train.json` (or your own file).
   - The script removes diacritics, fixes spacing/punctuation, normalizes
     characters, and writes the cleaned output to `preprocessed/cleaned.txt`.

2. **Train the BPE tokenizer**

   ```bash
   python train.py
   ```

   - Reads `preprocessed/cleaned.txt`
   - Builds character-level vocabulary with special tokens (`[UNK]`, `[PAD]`,
     `[BOS]`, `[EOS]`, space)
   - Runs the BPE merge loop until reaching a configurable vocabulary size
   - Writes artifacts to `BPE_tokenizer/`:
     * `vocab.json` — mapping token→ID
     * `merges.txt` — learned merge operations
     * `tokenizer_config.json` — metadata (vocab size, special tokens, etc.)

3. **Test the tokenizer**

   ```bash
   python test_tokenizer.py
   ```

   - Loads the saved tokenizer
   - Executes encode/decode round‑trip tests on sample Arabic text
   - Verifies handling of unknown tokens, special tokens, and serialization

4. **Evaluate & Compare (optional)**

   ```bash
   python evaluate_tokenizers.py
   ```

   - Performs simple evaluation of the BPE model against other tokenizers (e.g.
     WordPiece, Unigram) using the available dataset
   - Generates `evaluation_report.txt` with scores and examples

5. **Inspect artifacts / use in other code**

   The `tokenizer/tokenizer.py` exposes a `Tokenizer` class that can be used in
   downstream applications. After training, import and instantiate it:

   ```python
   from tokenizer.tokenizer import Tokenizer

   tok = Tokenizer.from_folder("BPE_tokenizer")
   ids = tok.encode("السلام عليكم")
   text = tok.decode(ids)
   ```

---

## Understanding the Components

| Component              | Description |
|------------------------|-------------|
| `run_cleaner.py`       | Normalize raw corpus text
| `train.py`             | Train BPE merges & build vocabulary
| `tokenizer/bpe_trainer.py` | Implementation of the BPE algorithm used by `train.py`
| `tokenizer/tokenizer.py` | Encoding / decoding logic; save/load helpers
| `test_tokenizer.py`    | Regression tests for encoding round‑trip
| `evaluate_tokenizers.py` | Evaluation script comparing different tokenizers
| `download_dataset.py`  | Fetch and preprocess the Hadith dataset

Special tokens are inserted at the start of the vocabulary and are configurable
from within `train.py`:

- `[UNK]` – unknown token for out‑of‑vocabulary pieces
- `[PAD]` – padding token (ID 1)
- `[BOS]`, `[EOS]` – begin/end-of-sequence markers
- `' '` – explicit space token (ID 4)

The BPE training loop iteratively merges the most frequent adjacent pair of
symbols until the target vocabulary size is reached. Merge rules are stored in
`merges.txt` and are applied greedily during encoding.

---

## Outputs and Artifacts

After a successful run of `train.py` you will have:

- `BPE_tokenizer/vocab.json` – the final token‑to‑ID mapping
- `BPE_tokenizer/merges.txt` – the sequence of merge operations (pairs)
- `BPE_tokenizer/tokenizer_config.json` – configuration metadata, including
  vocabulary size, special tokens, and training parameters

Use `Tokenizer.from_folder(path)` to load these artifacts in other projects.

---

## Tips & Customization

- **Changing vocabulary size:** edit `train.py` or pass a command‑line argument
  to set `target_vocab_size`.
- **Using a different corpus:** point `run_cleaner.py` / `train.py` at your own
  text file(s). The scripts are written to process newline-separated input.
- **Re-training:** delete the `BPE_tokenizer/` directory to force a fresh
  training run.
- **Extending special tokens:** modify the `SPECIAL_TOKENS` list in
  `tokenizer/tokenizer.py`.
