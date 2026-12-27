import joblib
from pathlib import Path

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"

model = joblib.load(MODEL_PATH)

# New customer reviews
reviews = [
    "This product is amazing and I love it!",
    "Very bad quality. I am disappointed.",
    "The service was excellent and friendly.",
    "Worst experience ever. I will never buy again."
]

# Predict sentiment
predictions = model.predict(reviews)

print("SENTIMENT ANALYSIS RESULTS")
print("-" * 45)

for review, prediction in zip(reviews, predictions):
    sentiment = "Positive 😊" if prediction == 1 else "Negative 😞"

    print("\nReview:", review)
    print("Predicted Sentiment:", sentiment)

print("\nPrediction completed successfully!")