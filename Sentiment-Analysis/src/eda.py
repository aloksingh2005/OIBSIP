import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "combined_sentiment.csv"
OUTPUT_DIR = BASE_DIR / "data"

# Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate reviews:", df.duplicated(subset=["review"]).sum())

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

# Plot sentiment distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="sentiment")
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment (0 = Negative, 1 = Positive)")
plt.ylabel("Number of Reviews")
plt.xticks([0, 1], ["Negative", "Positive"])
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "sentiment_distribution.png")
plt.show()

# Plot reviews by source
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="source")
plt.title("Number of Reviews by Source")
plt.xlabel("Dataset Source")
plt.ylabel("Number of Reviews")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "reviews_by_source.png")
plt.show()

print("\nEDA completed successfully!")
print("Charts saved in the data folder.")