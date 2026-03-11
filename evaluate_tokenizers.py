"""
evaluate_tokenizers.py
-----------------------
Loads the trained tokenizer from BPE_tokenizer/ and evaluates it
on the corresponding preprocessed text using three metrics:

  ┌─────────────────────────────────────────────────────────────────┐
  │  Fertility         = total tokens / total words                  │
  │                    (lower = better — fewer tokens per word)      │
  │                                                                  │
  │  Compression Ratio = total characters / total tokens            │
  │                    (higher = better — each token covers more     │
  │                     characters)                                  │
  │                                                                  │
  │  OOV Rate          = tokens that map to [UNK] / total tokens    │
  │                    (lower = better — fewer unknown words)        │
  └─────────────────────────────────────────────────────────────────┘

Results are printed to console and saved as  evaluation_report.txt
"""

import os
import json
from tokenizer.tokenizer import CustomBPETokenizer

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
TOKENIZER_DIR   = os.path.join(BASE_DIR, "BPE_tokenizer")
PREPROCESSED    = os.path.join(BASE_DIR, "preprocessed")
REPORT_PATH     = os.path.join(BASE_DIR, "evaluation_report.txt")
# ──────────────────────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════════════
#  Metric implementations
# ══════════════════════════════════════════════════════════════════════════════

def compute_fertility(tokenizer: CustomBPETokenizer, lines: list[str]) -> float:
    """
    Fertility = Σ(tokens in line) / Σ(words in line)

    A fertility close to 1.0 means every word becomes exactly one token.
    Values > 1.0 mean words are split into subwords (expected for BPE).
    Lower fertility → more compact representation.

    Args:
        tokenizer : Trained Tokenizer object.
        lines     : List of text lines (one hadith each).

    Returns:
        Average fertility (float).
    """
    total_tokens = 0
    total_words  = 0

    for line in lines:
        line = line.strip()
        if not line:
            continue
        words         = line.split()
        token_ids     = tokenizer.encode(line)
        total_words  += len(words)
        total_tokens += len(token_ids)

    if total_words == 0:
        return 0.0
    return round(total_tokens / total_words, 4)


def compute_compression_ratio(tokenizer: CustomBPETokenizer, lines: list[str]) -> float:
    """
    Compression Ratio = Σ(characters in line) / Σ(tokens in line)

    Higher ratio means each token represents more characters on average,
    i.e., the tokenizer compresses the text more aggressively.

    Args:
        tokenizer : Trained Tokenizer object.
        lines     : List of text lines (one hadith each).

    Returns:
        Average compression ratio (float).
    """
    total_chars  = 0
    total_tokens = 0

    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Count characters excluding spaces
        total_chars  += len(line.replace(" ", ""))
        total_tokens += len(tokenizer.encode(line))

    if total_tokens == 0:
        return 0.0
    return round(total_chars / total_tokens, 4)


def compute_oov_rate(tokenizer: CustomBPETokenizer, lines: list[str]) -> float:
    """
    OOV Rate = tokens mapped to [UNK] / total tokens

    A rate of 0.0 means the tokenizer covered all text without unknowns.
    Higher rates indicate vocabulary gaps for this corpus.

    Args:
        tokenizer : Trained Tokenizer object.
        lines     : List of text lines (one hadith each).

    Returns:
        OOV rate as a percentage (0.0 – 100.0).
    """
    unk_id       = tokenizer.vocab.get(tokenizer.UNK_TOKEN)
    total_tokens = 0
    unk_count    = 0

    for line in lines:
        line = line.strip()
        if not line:
            continue
        ids           = tokenizer.encode(line)
        total_tokens += len(ids)
        if unk_id is not None:
            unk_count += ids.count(unk_id)

    if total_tokens == 0:
        return 0.0
    return round((unk_count / total_tokens) * 100, 4)


# ══════════════════════════════════════════════════════════════════════════════
#  Report builder
# ══════════════════════════════════════════════════════════════════════════════

def build_report(results: dict) -> str:
    """
    Format a side-by-side report table from *results*.

    Args:
        results: dict  {variant_name: {"vocab_size": int,
                                       "fertility": float,
                                       "compression_ratio": float,
                                       "oov_rate": float}}
    Returns:
        Multi-line formatted string.
    """
    SEP = "=" * 75
    lines = []

    lines.append(SEP)
    lines.append("  HADITH DATASET — BPE TOKENIZER EVALUATION REPORT")
    lines.append(SEP)

    # ── Metric definitions ────────────────────────────────────────────────
    lines.append("""
  METRICS
  -------
  Fertility        = total tokens / total words
                     Lower is better — fewer subword splits per word.

  Compression Ratio= total chars (excl. spaces) / total tokens
                     Higher is better — each token covers more characters.

  OOV Rate         = [UNK] tokens / total tokens  (%)
                     Lower is better — fewer unknown words in vocabulary.
""")

    # ── Summary table ─────────────────────────────────────────────────────
    lines.append("-" * 75)
    lines.append(
        f"  {'Variant':<14} {'VocabSize':>10} {'Fertility':>10} "
        f"{'Compression':>12} {'OOV Rate (%)':>13}"
    )
    lines.append("-" * 75)

    for variant, m in results.items():
        lines.append(
            f"  {variant:<14} {m['vocab_size']:>10,} {m['fertility']:>10.4f} "
            f"{m['compression_ratio']:>12.4f} {m['oov_rate']:>12.4f}%"
        )

    lines.append("-" * 75)

    # ── Best / worst summary ──────────────────────────────────────────────
    if len(results) > 1:
        best_fert  = min(results, key=lambda v: results[v]["fertility"])
        best_comp  = max(results, key=lambda v: results[v]["compression_ratio"])
        best_oov   = min(results, key=lambda v: results[v]["oov_rate"])

        lines.append("")
        lines.append("  BEST PERFORMERS")
        lines.append(f"    Lowest Fertility        → {best_fert}")
        lines.append(f"    Highest Compression     → {best_comp}")
        lines.append(f"    Lowest OOV Rate         → {best_oov}")

    lines.append("")
    lines.append(SEP)
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  BPE Tokenizer Evaluation")
    print("  Metrics: Fertility | Compression Ratio | OOV Rate")
    print("=" * 65)

    results = {}

    variant = "CustomBPE"
    tokenizer_path = TOKENIZER_DIR
    text_path      = os.path.join(PREPROCESSED, "cleaned.txt")

    print(f"\n{'─' * 65}")
    print(f"  Evaluating  [{variant}]")

    # ── Load tokenizer ─────────────────────────────────────────────────
    if not os.path.exists(os.path.join(tokenizer_path, "vocab.json")):
        print(f"  [ERROR] Tokenizer files not found at: {tokenizer_path}")
        print("  Please run train.py first.")
        return
        
    print(f"  Loading tokenizer from    : {tokenizer_path}")
    tokenizer = CustomBPETokenizer.load(tokenizer_path)

    # ── Load text lines ────────────────────────────────────────────────
    if not os.path.exists(text_path):
        print(f"  [ERROR] Text file not found: {text_path}")
        print("  Please run run_cleaner.py first.")
        return
    with open(text_path, encoding="utf-8") as f:
        # We might only evaluate on a sample if it's too large, but for now we evaluate all
        lines = f.readlines()

    print(f"  Lines loaded              : {len(lines):,}")

    # ── Compute metrics ────────────────────────────────────────────────
    print("  Computing fertility ...")
    fertility = compute_fertility(tokenizer, lines)

    print("  Computing compression ratio ...")
    compression = compute_compression_ratio(tokenizer, lines)

    print("  Computing OOV rate ...")
    oov = compute_oov_rate(tokenizer, lines)

    vocab_size = tokenizer.get_vocab_size()

    results[variant] = {
        "vocab_size"        : vocab_size,
        "fertility"         : fertility,
        "compression_ratio" : compression,
        "oov_rate"          : oov,
    }

    print(f"  Vocab size        : {vocab_size:,}")
    print(f"  Fertility         : {fertility:.4f}")
    print(f"  Compression Ratio : {compression:.4f}")
    print(f"  OOV Rate          : {oov:.4f}%")

    # ── Build and save report ─────────────────────────────────────────────
    print(f"\n{'=' * 65}")
    report = build_report(results)
    print(report)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Report saved to : {REPORT_PATH}")
    print("=" * 65)


if __name__ == "__main__":
    main()
