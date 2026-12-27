import pandas as pd
import re
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "combined_sentiment.csv"
OUTPUT_PATH = BASE_DIR / "data" / "cleaned_sentiment.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Remove duplicate reviews
df = df.drop_duplicates(subset=["review"]).copy()

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Apply text cleaning
df["cleaned_review"] = df["review"].apply(clean_text)

# Remove empty reviews
df = df[df["cleaned_review"].str.len() > 0].copy()

# Save cleaned dataset
df.to_csv(OUTPUT_PATH, index=False)

print("Text cleaning completed successfully!")
print("Original dataset rows: 2748")
print("Rows after removing duplicates and empty reviews:", len(df))
print("\nFirst 5 cleaned reviews:")
print(df[["review", "cleaned_review", "sentiment"]].head())

print("\nCleaned dataset saved to:", OUTPUT_PATH)