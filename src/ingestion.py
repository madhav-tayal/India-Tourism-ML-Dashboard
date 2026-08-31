"""Getting the raw dataset onto disk.

The data comes from Kaggle, but the Kaggle API needs a token in
~/.kaggle/kaggle.json and that is always the first thing that breaks on
somebody else's laptop. So a copy of the raw file is committed under
data/raw/ and used whenever the download can't happen.
"""

import os
import zipfile

import pandas as pd

from src.config import load_config, project_path


def _raw_dir(cfg):
    path = project_path(cfg["data"]["raw_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def download_dataset(cfg=None, force=False):
    """Pull the dataset from Kaggle. Returns True if we actually downloaded."""
    cfg = cfg or load_config()
    raw_dir = _raw_dir(cfg)
    source = raw_dir / cfg["data"]["source_file"]

    if source.exists() and not force:
        print(f"Raw data already here ({source.name}), skipping download.")
        return False

    try:
        # imported lazily - the kaggle package tries to authenticate on import
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()

        print("Downloading dataset from Kaggle...")
        api.dataset_download_files(cfg["data"]["kaggle_dataset"], path=raw_dir, unzip=False)

        zip_name = cfg["data"]["kaggle_dataset"].split("/")[-1] + ".zip"
        zip_path = raw_dir / zip_name
        print("Extracting...")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(raw_dir)

        print("Dataset ready.")
        return True

    except Exception as err:  # no kaggle package, no token, no internet...
        print(f"Kaggle download failed ({type(err).__name__}: {err})")
        if source.exists():
            print("Falling back to the copy in data/raw.")
            return False
        raise RuntimeError(
            "Could not download the dataset and there is no local copy in "
            f"{raw_dir}. Set up your Kaggle token or drop the CSV in there manually."
        ) from err


def load_data(cfg=None):
    """Read the raw file into a DataFrame (CSV first, Excel as backup)."""
    cfg = cfg or load_config()
    raw_dir = _raw_dir(cfg)
    source = raw_dir / cfg["data"]["source_file"]

    if source.exists():
        print(f"Loading {source.name}...")
        return pd.read_csv(source)

    # whatever else landed in there
    for name in sorted(os.listdir(raw_dir)):
        if name.endswith(".csv"):
            print(f"Loading {name}...")
            return pd.read_csv(raw_dir / name)
        if name.endswith((".xlsx", ".xls")):
            print(f"Loading {name}...")
            return pd.read_excel(raw_dir / name)

    raise FileNotFoundError(f"Nothing readable in {raw_dir}")


def save_processed_data(df, output_path=None, cfg=None):
    cfg = cfg or load_config()
    path = project_path(output_path or cfg["data"]["processed_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} rows -> {path.relative_to(project_path('.'))}")
    return path
