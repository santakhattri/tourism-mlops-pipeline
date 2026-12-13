# Stage 1 - Data registration
# Uploads the raw tourism dataset to a Hugging Face dataset repository, so that every later stage
# (data preparation, model training) reads the same versioned copy of the data.
import os
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

DATASET_NAME = "tourism-package-prediction"
RAW_FILE = "tourism.csv"
PROJECT_DIR = Path(__file__).resolve().parents[1]      # .../tourism_project (independent of the working directory)
DATA_PATH = PROJECT_DIR / "data" / RAW_FILE


def main():
    token = os.getenv("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set. Add it as a Colab secret / GitHub Actions secret and try again.")
    if not DATA_PATH.exists():
        sys.exit(f"{DATA_PATH} not found. Upload {RAW_FILE} into the tourism_project/data folder first.")

    df = pd.read_csv(DATA_PATH)
    print(f"Registering {RAW_FILE}: {df.shape[0]} rows x {df.shape[1]} columns")

    api = HfApi(token=token)
    repo_id = f"{api.whoami()['name']}/{DATASET_NAME}"

    # Create the dataset repository if it does not exist yet (public, so the app and the evaluators can read it)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
    api.upload_file(path_or_fileobj=str(DATA_PATH), path_in_repo=RAW_FILE, repo_id=repo_id,
                    repo_type="dataset", commit_message="Register raw tourism dataset")
    print(f"Dataset registered: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
