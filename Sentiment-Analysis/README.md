# Sentiment Analysis – Oasis Infobyte Internship

## 📌 Project Overview

This project focuses on analyzing customer reviews and classifying them into Positive and Negative sentiments using Natural Language Processing (NLP) and Machine Learning.

The analysis uses customer reviews from Amazon, IMDb, and Yelp.

## 🎯 Project Objectives

- Combine reviews from multiple sources.
- Explore and understand sentiment distribution.
- Clean and preprocess text data.
- Convert text into numerical features using TF-IDF.
- Train a Logistic Regression model.
- Evaluate model performance.
- Predict sentiment for new customer reviews.

## 📂 Dataset Information

Dataset: UCI Sentiment Labelled Sentences

Sources:
- Amazon: 1,000 reviews
- Yelp: 1,000 reviews
- IMDb: 748 reviews

Total original reviews: 2,748

After removing duplicate and empty reviews: 2,730

Sentiment labels:
- 0 = Negative
- 1 = Positive

Dataset source:
https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences

## 🛠️ Technologies Used

- Python 3.13.7
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- NLTK
- WordCloud
- Joblib

## ⚙️ Project Workflow

1. Data Collection – Loaded Amazon, IMDb, and Yelp review datasets.
2. Data Integration – Combined all reviews into one dataset.
3. Exploratory Data Analysis – Examined sentiment distribution, missing values, and duplicate reviews.
4. Text Preprocessing – Converted text to lowercase and removed URLs, special characters, and extra spaces.
5. Feature Extraction – Applied TF-IDF Vectorization.
6. Model Training – Trained a Logistic Regression classifier.
7. Model Evaluation – Evaluated predictions using accuracy, precision, recall, F1-score, and a confusion matrix.
8. Sentiment Prediction – Tested the trained model on new customer reviews.

## 🤖 Machine Learning Model

Algorithm: Logistic Regression

Feature Extraction: TF-IDF Vectorizer

Train-Test Split:
- Training data: 80%
- Testing data: 20%

Random State: 42

## 📊 Model Performance

*Accuracy: 81.32%*

| Metric | Negative | Positive |
|---|---:|---:|
| Precision | 0.83 | 0.80 |
| Recall | 0.79 | 0.84 |
| F1-Score | 0.81 | 0.82 |

Confusion Matrix:

```text
[[213, 58],
 [44, 231]]
 ```


 ## 📈 Visualizations

### 1. Sentiment Distribution
![Sentiment Distribution](data/sentiment_distribution.png)

### 2. Reviews by Source
![Reviews by Source](data/reviews_by_source.png)

### 3. Confusion Matrix
![Confusion Matrix](reports/confusion_matrix.png)

### 4. Model Performance
![Model Performance](reports/model_performance.png)

## 📁 Project Structure

Sentiment-Analysis/
├── data/
├── models/
├── reports/
├── src/
└── README.md

## ▶️ How to Run the Project

Install the required libraries:

```bash
python -m pip install pandas numpy matplotlib seaborn nltk scikit-learn wordcloud joblib
```

Run the scripts from the Sentiment-Analysis folder:

```bash
python src/combine_data.py
python src/eda.py
python src/clean_text.py
python src/train_model.py
python src/predict_sentiment.py
python src/visualize_results.py
```

## ✅ Conclusion

This project demonstrates how Natural Language Processing and Machine Learning can classify customer reviews as positive or negative.

The Logistic Regression model achieved 81.32% accuracy on the test dataset.

---

*Project:* Sentiment Analysis  
*Internship:* Oasis Infobyte  
*Developer:* Alok Kumar Singh