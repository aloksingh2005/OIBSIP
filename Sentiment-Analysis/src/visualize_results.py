import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cleaned_sentiment.csv"
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"
OUTPUT_DIR = BASE_DIR / "reports"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load data and model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

X = df["cleaned_review"]
y = df["sentiment"]

# Recreate the same testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Predictions
y_pred = model.predict(X_test)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)
plt.title("Sentiment Analysis - Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)
plt.show()

# Classification performance
report = classification_report(
    y_test,
    y_pred,
    target_names=["Negative", "Positive"],
    output_dict=True
)

metrics = pd.DataFrame({
    "Sentiment": ["Negative", "Positive"],
    "Precision": [
        report["Negative"]["precision"],
        report["Positive"]["precision"]
    ],
    "Recall": [
        report["Negative"]["recall"],
        report["Positive"]["recall"]
    ],
    "F1-Score": [
        report["Negative"]["f1-score"],
        report["Positive"]["f1-score"]
    ]
})

metrics.set_index("Sentiment").plot(
    kind="bar",
    figsize=(9, 5),
    ylim=(0, 1),
    rot=0
)

plt.title("Model Performance by Sentiment")
plt.ylabel("Score")
plt.xlabel("Sentiment")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "model_performance.png", dpi=300)
plt.show()

print("Visualizations generated successfully!")
print("Saved in:", OUTPUT_DIR)