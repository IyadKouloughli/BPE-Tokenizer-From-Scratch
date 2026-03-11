# run_cleaner.py
"""
run_cleaner.py
--------------
Reads Arabic_Text from hadith_data/train.json and produces one cleaned text
file under preprocessed/ (one line per hadith):

  cleaned.txt  — diacritics REMOVED + text NORMALIZED

Preprocessing pipeline (in order):
    [ALL steps]
        1. Strip invisible Unicode control characters (U+200F, U+200E, …)
        2. Remove Tatweel (Kashida) if it exists
        3. Unify Alif variants → bare Alif (ا)
        4. Normalize Arabic-Indic numerals → Western Arabic (0-9)
        5. Normalize Arabic-specific punctuation → Latin equivalents
        6. Remove punctuation characters (.,,;:\"'(){}[]«»؟،؛ etc.)
        7. Remove non-Arabic characters (Latin letters, digits, symbols)
        8. Strip all Arabic harakat / tashkeel (diacritics)
        9. Collapse extra whitespace
"""

import os           # Standard library module for interacting with the operating system (paths, directories)
import re           # Standard library module for Regular Expressions (pattern-based text manipulation)
import json         # Standard library module for parsing JSON files


# ─── Paths ────────────────────────────────────────────────────────────────────

# os.path.abspath(__file__) converts the path of this script to an absolute path
# os.path.dirname(...) gets the parent directory of this script → the project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Build the full path to the input JSON file: <project_root>/hadith_data/train.json
TRAIN_JSON = os.path.join(BASE_DIR, "hadith_data", "train.json")

# Build the full path to the output directory: <project_root>/preprocessed/
OUT_DIR = os.path.join(BASE_DIR, "preprocessed")

# ──────────────────────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — Invisible character removal
# ══════════════════════════════════════════════════════════════════════════════
#
#  These Unicode control characters are invisible but can corrupt text processing:
#    U+200F  Right-to-Left Mark      — forces text direction right-to-left
#    U+200E  Left-to-Right Mark      — forces text direction left-to-right
#    U+200B  Zero Width Space        — invisible space that can break tokenization
#    U+200C  Zero Width Non-Joiner   — prevents Arabic letter joining
#    U+200D  Zero Width Joiner       — forces Arabic letter joining
#    U+FEFF  Byte Order Mark         — often appears at the start of UTF-8 files
#
# re.compile() pre-compiles the pattern into a reusable regex object (faster than re.sub() inline)
# The character class [...] matches any ONE of the listed Unicode characters
_INVISIBLE_RE = re.compile(r'[\u200f\u200e\u200b\u200c\u200d\ufeff]')

def remove_invisible(text: str) -> str:
    """Strip invisible Unicode control characters from *text*."""
    # .sub('', text) replaces every match with an empty string (i.e., deletes them)
    return _INVISIBLE_RE.sub('', text)


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — Tatweel (Kashida) removal
# ══════════════════════════════════════════════════════════════════════════════
#
#  Tatweel (U+0640) is used to stretch Arabic letters for typographic justification.
#  It carries no semantic meaning and should be removed for consistent tokenization.

def remove_tatweel(text: str) -> str:
    """Remove Arabic Tatweel (Kashida) character (U+0640)."""
    return text.replace('\u0640', '')


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — Alif variant unification
# ══════════════════════════════════════════════════════════════════════════════
#
#  Arabic has multiple shapes of the letter Alif, each encoded separately in Unicode.
#  Unifying them reduces the vocabulary size and improves tokenization consistency:
#
#    أ  U+0623  Alif with Hamza-above  → ا (U+0627)
#    إ  U+0625  Alif with Hamza-below  → ا (U+0627)
#    آ  U+0622  Alif with Madda-above  → ا (U+0627)
#    ٱ  U+0671  Alif Wasla             → ا (U+0627)
#
# The regex character class matches any of the four Alif variants
_ALIF_RE = re.compile(r'[\u0623\u0625\u0622\u0671]')

def unify_alif(text: str) -> str:
    """Map all Alif variant shapes to bare Alif (ا U+0627)."""
    # Replace every matched Alif variant with plain Alif '\u0627'
    return _ALIF_RE.sub('\u0627', text)


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 4 — Numeral and punctuation normalization
# ══════════════════════════════════════════════════════════════════════════════
#
#  Arabic texts often use Arabic-Indic numerals and Arabic punctuation marks.
#  Mapping them to their Western equivalents makes downstream processing uniform:
#
#  Arabic-Indic digits (U+0660–U+0669):
#    ٠١٢٣٤٥٦٧٨٩  →  0123456789
#
#  Arabic punctuation:
#    ؟  U+061F  Arabic Question Mark  →  ?
#    ؛  U+061B  Arabic Semicolon      →  ;
#    ،  U+060C  Arabic Comma          →  ,
#
# str.maketrans(source_chars, dest_chars) creates a character-to-character
# translation table: each character in source is mapped to the corresponding
# character in dest (same position).
_ARABIC_INDIC_DIGITS = str.maketrans(
    '٠١٢٣٤٥٦٧٨٩',  # Arabic-Indic numerals  U+0660–U+0669
    '0123456789'    # Western Arabic numerals 0–9
)

# Same approach for Arabic punctuation: 3 chars mapped to their Latin equivalents
_ARABIC_PUNCT = str.maketrans(
    '؟؛،',  # Arabic  ?  ;  ,
    '?;,'   # Latin   ?  ;  ,
)

def normalize_numerals_punct(text: str) -> str:
    """Normalize Arabic-Indic digits to 0-9 and Arabic punctuation to Latin forms."""
    # text.translate(table) applies the translation table: O(n) single pass
    text = text.translate(_ARABIC_INDIC_DIGITS)  # replace Arabic-Indic digits
    text = text.translate(_ARABIC_PUNCT)          # replace Arabic punctuation
    return text


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 5 — PUNCTUATION REMOVAL
# ══════════════════════════════════════════════════════════════════════════════
#
#  Remove ASCII and common Arabic punctuation characters left after
#  normalization so that the tokenizer doesn't learn punctuation-attached merges.
#  This removes characters like: . , ; : " ' ( ) { } [ ] « » … and Arabic marks '،', '؛', '؟'.
#
_PUNCT_RE = re.compile(r'[!"#\$%&\'\(\)\*\+,\-\./:;<=>\?@\[\\\]^_`\{\|\}~«»“”‘’…،؛؟]')

def remove_punctuation(text: str) -> str:
    """Remove common ASCII and Arabic punctuation characters from *text*."""
    return _PUNCT_RE.sub('', text)


# ══════════════════════════════════════════════════════════════════════════════
#  STEP — REMOVE NON-ARABIC CHARACTERS
# ══════════════════════════════════════════════════════════════════════════════
# Keep only Arabic script characters and whitespace. This removes Latin letters,
# Western digits (0-9), and other symbols that are not in Arabic blocks.
# Unicode ranges cover Arabic blocks and presentation forms to retain Arabic letters.
_NON_ARABIC_RE = re.compile(r"[^\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF\s]")

def remove_non_arabic(text: str) -> str:
    """Remove characters that are not Arabic script or whitespace."""
    return _NON_ARABIC_RE.sub('', text)


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 5 — Diacritics removal
# ══════════════════════════════════════════════════════════════════════════════
#
#  Arabic diacritics (harakat / tashkeel) are vowel marks written above or below
#  the base letters. They are optional in everyday text and add noise to a BPE
#  tokenizer vocabulary (the same word can appear with and without harakat).
#  Removing them reduces vocabulary fragmentation.
#
#  Unicode ranges covered:
#    U+0610–U+061A  Extended Arabic marks (e.g. U+0610 ◌ؐ)
#    U+064B–U+065F  Core harakat: fatha, damma, kasra, shadda, sukun, tanwin, …
#    U+0670         Superscript Alef (short vowel sign above the letter)
#
# The regex covers all three ranges in one character class
_HARAKAT_RE = re.compile(r'[\u0610-\u061a\u064b-\u065f\u0670]')

def remove_diacritics(text: str) -> str:
    """Remove all Arabic harakat / tashkeel from *text*."""
    # Replace every diacritic character with an empty string (i.e., delete it)
    return _HARAKAT_RE.sub('', text)


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 6 — Whitespace cleanup (always applied last)
# ══════════════════════════════════════════════════════════════════════════════

def clean_whitespace(text: str) -> str:
    """Collapse consecutive spaces into one and strip leading/trailing whitespace."""
    # re.sub(r' +', ' ', text) replaces one-or-more spaces with a single space
    # .strip() removes any leading or trailing whitespace from the result
    return re.sub(r' +', ' ', text).strip()


# ══════════════════════════════════════════════════════════════════════════════
#  Preprocessing pipeline
# ═════════════════════════════════════════════════════════════════════════════=

# Remove Western digits (0-9) after numeral normalization
_DIGITS_RE = re.compile(r'[0-9]')

def remove_digits(text: str) -> str:
    """Remove ASCII digits 0-9 from *text* (applied after numeral normalization)."""
    return _DIGITS_RE.sub('', text)


def preprocess(text: str) -> str:
    """
    Apply the full preprocessing pipeline to a single Arabic text string.

    Steps applied (in order):
        1. Remove invisible Unicode control characters
        2. Remove Tatweel (Kashida)
        3. Unify Alif variants to bare Alif
        4. Normalize Arabic-Indic numerals and punctuation
        5. Remove Western digits (0-9) produced by normalization
        6. Remove all Arabic diacritics (harakat)
        7. Remove punctuation characters
        8. Remove non-Arabic characters (Latin letters, symbols)
        9. Clean up whitespace
    """
    text = remove_invisible(text)           # Step 1: delete invisible control chars
    text = remove_tatweel(text)             # Step 2: remove Tatweel (Kashida)
    text = unify_alif(text)                 # Step 3: unify all Alif shapes → ا
    text = normalize_numerals_punct(text)   # Step 4: Arabic-Indic digits/punct → Latin
    text = remove_digits(text)              # Step 5: remove Western digits 0-9
    text = remove_diacritics(text)          # Step 6: strip harakat / tashkeel
    text = remove_punctuation(text)         # Step 7: remove punctuation characters
    text = remove_non_arabic(text)          # Step 8: remove non-Arabic characters (Latin, etc.)
    text = clean_whitespace(text)           # Step 9: collapse extra spaces
    return text


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # Print a decorative header so the user knows the script has started
    print("=" * 65)
    print("  Arabic Text Preprocessing — Normalize + Remove Diacritics")
    print("=" * 65)
    print()

    # Print the ordered list of pipeline steps for transparency
    print("  Pipeline steps:")
    print("    [1] Remove invisible Unicode chars")
    print("    [2] Remove Tatweel (Kashida)")
    print("    [3] Alif variant unification")
    print("    [4] Numeral + punctuation normalization")
    print("    [5] Remove diacritics / harakat")
    print("    [6] Remove punctuation characters")
    print("    [7] Remove non-Arabic characters (digits, Latin, etc.)")
    print("    [8] Whitespace cleanup")
    print()

    # ── Step A: Load dataset ─────────────────────────────────────────────────

    # Inform the user which file is being loaded
    print(f"[1/3] Loading  {TRAIN_JSON} ...")

    # open() opens the file in read mode; 'with' ensures it is closed automatically
    # json.load(f) parses the entire JSON file into a Python list of dictionaries
    with open(TRAIN_JSON, encoding="utf-8") as f:
        data = json.load(f)

    # Report how many rows (hadiths) were loaded — :, formats the number with commas
    print(f"      Loaded {len(data):,} rows.")

    # ── Step B: Extract the Arabic_Text field ────────────────────────────────

    print("\n[2/3] Extracting 'Arabic_Text' column ...")

    arabic_texts = []   # empty list that will hold one string per hadith
    empty_count = 0     # counter for rows that have no Arabic text

    # Iterate over every row (dictionary) in the loaded JSON list
    for row in data:
        # row.get("Arabic_Text", "") safely retrieves the value; defaults to "" if key missing
        # the trailing `or ""` converts None to "" in case the value is explicitly null in JSON
        text = row.get("Arabic_Text", "") or ""

        # Count rows where the text is empty (or only whitespace)
        if not text.strip():
            empty_count += 1

        # Append the raw text (even if empty) to keep one entry per hadith
        arabic_texts.append(text)

    # Report statistics about the extracted texts
    print(f"      Total texts  : {len(arabic_texts):,}")
    print(f"      Empty / null : {empty_count:,}")

    # ── Step C: Apply pipeline and save ─────────────────────────────────────

    # Inform the user where the output will be saved
    print(f"\n[3/3] Applying pipeline and saving to  {OUT_DIR}/")

    # os.makedirs() creates OUT_DIR and any missing parent directories
    # exist_ok=True means no error is raised if the directory already exists
    os.makedirs(OUT_DIR, exist_ok=True)

    # Build the full output file path: <project_root>/preprocessed/cleaned.txt
    out_path = os.path.join(OUT_DIR, "cleaned.txt")

    # Apply the preprocessing pipeline to every text in the list
    # This is a list comprehension: equivalent to a for-loop that appends preprocess(t)
    processed = [preprocess(t) for t in arabic_texts]

    # Count how many processed texts are non-empty (have at least one non-space character)
    non_empty = sum(1 for p in processed if p.strip())

    # Open the output file for writing (creates it if it doesn't exist, overwrites if it does)
    with open(out_path, "w", encoding="utf-8") as f_out:
        # Join all processed texts with a newline so each hadith occupies one line
        f_out.write("\n".join(processed))

    # Print a summary of what was saved
    print(f"\n  [cleaned]  Diacritics REMOVED | NORMALIZED")
    print(f"    Saved        : {out_path}")
    print(f"    Total lines  : {len(processed):,}")
    print(f"    Non-empty    : {non_empty:,}")

    # Print a closing decorative footer to signal successful completion
    print("\n" + "=" * 65)
    print("  Done! Cleaned file is ready in  preprocessed/cleaned.txt")
    print("=" * 65)


# Standard Python entry-point guard:
# __name__ == "__main__" is True only when this script is run directly
# (not when it is imported as a module by another script)
if __name__ == "__main__":
    main()
