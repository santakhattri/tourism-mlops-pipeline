# Stage 2 - Data preparation
# Loads the registered raw dataset from the Hugging Face Hub, cleans it, splits it into train / test sets
# and uploads the four resulting files back to the same dataset repository.
import os
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from sklearn.model_selection import train_test_split

DATASET_NAME = "tourism-package-prediction"
RAW_FILE = "tourism.csv"
TARGET = "ProdTaken"
ID_COLUMNS = ["Unnamed: 0", "CustomerID"]
TEST_SIZE = 0.2
RANDOM_STATE = 42
PROJECT_DIR = Path(__file__).resolve().parents[1]          # .../tourism_project (independent of the working directory)
DATA_DIR = PROJECT_DIR / "data"
SPLIT_FILES = ["Xtrain.csv", "Xtest.csv", "ytrain.csv", "ytest.csv"]


def clean_data(df):
    """Apply the cleaning rules and return the cleaned dataframe."""
    rows_before = len(df)
    df = df.drop(columns=[c for c in ID_COLUMNS if c in df.columns])            # 1. identifier columns

    for col in df.columns:                                                     # remove accidental spaces in text labels
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].str.strip()

    if "Gender" in df.columns:                                                 # 2. typo in a category label
        df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

    if {"Designation", "ProductPitched"} <= set(df.columns):                   # 3. redundant column
        one_to_one = (df.groupby("ProductPitched")["Designation"].nunique().max() == 1
                      and df.groupby("Designation")["ProductPitched"].nunique().max() == 1)
        if one_to_one:
            df = df.drop(columns=["Designation"])
            print("Dropped 'Designation' (one-to-one with 'ProductPitched')")
        else:
            print("'Designation' kept: it is no longer one-to-one with 'ProductPitched'")

    n_dup = int(df.duplicated().sum())                                         # 4. duplicate customers
    df = df.drop_duplicates()
    print(f"Removed {n_dup} duplicate rows ({rows_before} -> {len(df)} rows)")

    n_missing = int(df.isnull().sum().sum())                                   # report only: imputation happens in the model pipeline
    print(f"Missing values left in the data: {n_missing}")
    return df.dropna(subset=[TARGET]).reset_index(drop=True)


def main():
    token = os.getenv("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set. Add it as a Colab secret / GitHub Actions secret and try again.")

    api = HfApi(token=token)
    repo_id = f"{api.whoami()['name']}/{DATASET_NAME}"

    # Load the raw data that stage 1 registered on the Hub
    try:
        raw_path = hf_hub_download(repo_id=repo_id, filename=RAW_FILE, repo_type="dataset", token=token)
    except Exception as err:
        sys.exit(f"Could not download {RAW_FILE} from {repo_id}: {err}\nRun the data registration stage first.")
    df = clean_data(pd.read_csv(raw_path))

    # Stratified train / test split
    X, y = df.drop(columns=[TARGET]), df[TARGET].astype(int)
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    print(f"Train: {Xtrain.shape[0]} rows ({ytrain.mean():.1%} buyers) | Test: {Xtest.shape[0]} rows ({ytest.mean():.1%} buyers)")

    # Save locally, then upload to the dataset repository
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in zip(SPLIT_FILES, [Xtrain, Xtest, ytrain, ytest]):
        part.reset_index(drop=True).to_csv(DATA_DIR / name, index=False)
        api.upload_file(path_or_fileobj=str(DATA_DIR / name), path_in_repo=name, repo_id=repo_id,
                        repo_type="dataset", commit_message=f"Add {name}")
        print(f"Uploaded {name}")
    print(f"Prepared data available at: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
