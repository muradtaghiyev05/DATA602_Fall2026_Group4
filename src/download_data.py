"""
Download the project dataset from the private Hugging Face repository.

Dataset: https://huggingface.co/datasets/DATA602-Group4/llm-sycophancy-pushback

The files are saved into the same folders as in this GitHub repository
(data/raw, data/processed, data/sample, data/metadata), so all other
scripts and notebooks work without changing any paths.

Access:
    The dataset is private. You must be a member of the DATA602-Group4
    organization on Hugging Face (course staff are added with read access).

    Log in once before running this script:
        hf auth login
    or set an access token in the HF_TOKEN environment variable
    (for example in your .env file: HF_TOKEN=hf_...).

Usage:
    python src/download_data.py                # download everything
    python src/download_data.py --only raw     # only data/raw
    python src/download_data.py --revision <commit_hash>
                                               # an exact dataset version
"""

import argparse
import os

from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

load_dotenv()

REPO_ID = "DATA602-Group4/llm-sycophancy-pushback"
FOLDERS = ["raw", "processed", "sample", "metadata"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--only",
        choices=FOLDERS,
        help="download only one data folder",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="dataset commit hash or branch (default: latest main)",
    )
    args = parser.parse_args()

    folders = [args.only] if args.only else FOLDERS
    patterns = [f"data/{folder}/*" for folder in folders]

    # Save into the repository root, so files land in ./data/...
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    print(f"Downloading {REPO_ID} ({', '.join(patterns)})")

    try:
        path = snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=args.revision,
            allow_patterns=patterns,
            local_dir=repo_root,
            token=os.getenv("HF_TOKEN") or None,
        )
    except (RepositoryNotFoundError, GatedRepoError):
        raise SystemExit(
            "Could not access the dataset. It is private: make sure you are a "
            "member of the DATA602-Group4 organization on Hugging Face and run "
            "`hf auth login` (or set HF_TOKEN) first."
        )

    print("\nDownloaded files:")
    for folder in folders:
        folder_path = os.path.join(path, "data", folder)
        if not os.path.isdir(folder_path):
            continue
        for name in sorted(os.listdir(folder_path)):
            size_mb = os.path.getsize(os.path.join(folder_path, name)) / 1e6
            print(f"  data/{folder}/{name}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
