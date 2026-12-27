import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SOURCE_DIR = DATA_DIR / "sentiment labelled sentences"

files = [
    "amazon_cells_labelled.txt",
    "imdb_labelled.txt",
    "yelp_labelled.txt"
]

all_data = []

# Load and combine all three datasets
for file in files:
    df = pd.read_csv(
        SOURCE_DIR / file,
        sep="\t",
        header=None,
        names=["review", "sentiment"],
        encoding="utf-8"
    )
    df["source"] = file.replace("_labelled.txt", "")
    all_data.append(df)

combined_df = pd.concat(all_data, ignore_index=True)

# Save combined dataset
output_path = DATA_DIR / "combined_sentiment.csv"
combined_df.to_csv(output_path, index=False)

print("Dataset combined successfully!")
print("Total reviews:", len(combined_df))
print("\nSentiment distribution:")
print(combined_df["sentiment"].value_counts())
print("\nSource distribution:")
print(combined_df["source"].value_counts())
print("\nDataset shape:", combined_df.shape)