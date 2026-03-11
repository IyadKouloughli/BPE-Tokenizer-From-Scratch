"""
download_dataset.py
--------------------
Downloads the 'meeAtif/hadith_datasets' dataset from HuggingFace (https://huggingface.co/datasets/meeAtif/hadith_datasets) and saves
all splits to disk. Includes:
  - retry logic in case of network issues
  - split-by-split verification (row counts, column names)
  - saves each split as a JSON file for easy inspection
"""

import os
import time
import json
from datasets import load_dataset, DatasetDict

# ─── Configuration ────────────────────────────────────────────────────────────
DATASET_NAME   = "meeAtif/hadith_datasets"
SAVE_DIR       = os.path.join(os.path.dirname(__file__), "hadith_data")
MAX_RETRIES    = 5          # number of download attempts before giving up
RETRY_DELAY    = 10         # seconds to wait between retries
# ──────────────────────────────────────────────────────────────────────────────


def download_with_retry(dataset_name: str, max_retries: int, delay: int) -> DatasetDict:
    """
    Attempt to load the dataset from HuggingFace, retrying on failure.

    Args:
        dataset_name: HuggingFace dataset identifier.
        max_retries:  Maximum number of download attempts.
        delay:        Seconds to wait between attempts.

    Returns:
        A DatasetDict containing all available splits.

    Raises:
        RuntimeError if all retry attempts fail.
    """
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            print(f"\n[Attempt {attempt}/{max_retries}] Downloading '{dataset_name}' ...")
            ds = load_dataset(dataset_name)
            print(f"  [OK] Download successful on attempt {attempt}.")
            return ds
        except Exception as e:
            last_error = e
            print(f"  ✗ Attempt {attempt} failed: {e}")
            if attempt < max_retries:
                print(f"    Retrying in {delay} seconds ...")
                time.sleep(delay)

    raise RuntimeError(
        f"Failed to download '{dataset_name}' after {max_retries} attempts.\n"
        f"Last error: {last_error}"
    )


def verify_dataset(ds: DatasetDict) -> None:
    """
    Print a summary of every split in the dataset so you can confirm
    the download is complete and correct.

    Args:
        ds: The downloaded DatasetDict.
    """
    print("\n" + "=" * 60)
    print("  DATASET VERIFICATION SUMMARY")
    print("=" * 60)
    print(f"  Available splits : {list(ds.keys())}")

    total_rows = 0
    for split_name, split_data in ds.items():
        num_rows    = len(split_data)
        column_names = split_data.column_names
        total_rows  += num_rows
        print(f"\n  Split : '{split_name}'")
        print(f"    Rows    : {num_rows:,}")
        print(f"    Columns : {column_names}")

        # Show a sample row so we can confirm the content looks right
        if num_rows > 0:
            sample = split_data[0]
            print(f"    Sample  :")
            for col, val in sample.items():
                # Truncate long values for readability
                display_val = str(val)
                if len(display_val) > 120:
                    display_val = display_val[:120] + " ..."
                print(f"      {col}: {display_val}")

    print(f"\n  Total rows across all splits : {total_rows:,}")
    print("=" * 60)


def save_dataset(ds: DatasetDict, save_dir: str) -> None:
    """
    Save every split of the dataset:
      1. As a HuggingFace Arrow dataset (fast re-loading with load_from_disk).
      2. As a plain JSON file (easy human inspection).

    Args:
        ds:       The DatasetDict to save.
        save_dir: Root folder where data will be stored.
    """
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n[Saving] Destination folder : {save_dir}")

    for split_name, split_data in ds.items():
        # ── 1. Arrow / HuggingFace native format ──────────────────────────
        arrow_path = os.path.join(save_dir, split_name)
        split_data.save_to_disk(arrow_path)
        print(f"  [OK] '{split_name}' saved (Arrow) → {arrow_path}")

        # ── 2. JSON for easy inspection ────────────────────────────────────
        json_path = os.path.join(save_dir, f"{split_name}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(split_data.to_list(), f, ensure_ascii=False, indent=2)
        print(f"  [OK] '{split_name}' saved (JSON)  → {json_path}")

    print("\n  All splits saved successfully.")


def main():
    print("=" * 60)
    print("  HuggingFace Dataset Downloader")
    print(f"  Dataset : {DATASET_NAME}")
    print("=" * 60)

    # Step 1 – Download
    ds = download_with_retry(DATASET_NAME, MAX_RETRIES, RETRY_DELAY)

    # Step 2 – Verify
    verify_dataset(ds)

    # Step 3 – Save to disk
    save_dataset(ds, SAVE_DIR)

    print("\n[Done] Dataset is ready in:", SAVE_DIR)


if __name__ == "__main__":
    main()
