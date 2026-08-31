"""Run the whole pipeline: fetch -> clean -> features -> train.

    python main.py                 # normal run, reuses the raw file if present
    python main.py --refresh       # force a fresh pull from Kaggle
    python main.py --skip-train    # just rebuild the processed CSV
"""

import argparse
import sys

from src.config import load_config
from src.feature_engg import create_features
from src.ingestion import download_dataset, load_data, save_processed_data
from src.preprocessing import clean_data, format_columns
from src.train import train_model


def run_pipeline(refresh=False, skip_train=False):
    cfg = load_config()

    print("[1/5] getting the raw data")
    download_dataset(cfg, force=refresh)
    df = load_data(cfg)
    print(f"      {len(df)} rows, {len(df.columns)} columns")

    print("[2/5] cleaning")
    df = format_columns(df)
    df = clean_data(df)
    print(f"      {len(df)} rows kept, {df['state'].nunique()} states")

    print("[3/5] building features")
    df = create_features(df)

    print("[4/5] saving processed data")
    save_processed_data(df, cfg=cfg)

    if skip_train:
        print("[5/5] skipping training (--skip-train)")
        return df

    print("[5/5] training the revenue model")
    train_model(df, cfg)

    print("\nDone. Start the dashboard with:  streamlit run dashboard/app.py")
    return df


def main():
    parser = argparse.ArgumentParser(description="India tourism ML pipeline")
    parser.add_argument(
        "--refresh", action="store_true", help="re-download the dataset from Kaggle"
    )
    parser.add_argument(
        "--skip-train", action="store_true", help="stop after writing the processed CSV"
    )
    args = parser.parse_args()

    try:
        run_pipeline(refresh=args.refresh, skip_train=args.skip_train)
    except Exception as err:
        print(f"\nPipeline failed: {type(err).__name__}: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
