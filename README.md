# Movie Review Sentiment Classifier

A machine learning model that classifies IMDB movie reviews as **Positive** or **Negative** using TF-IDF vectorization and Logistic Regression.

## Overview

This project builds an end-to-end sentiment analysis pipeline: cleaning raw text, converting it into numerical features, training a classifier, and evaluating its performance on unseen reviews.

## Dataset

- **Source:** [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- 50,000 movie reviews, evenly split between positive and negative sentiment.

## Approach

1. **Text Cleaning** — removed HTML tags, punctuation, and non-alphabetic characters; lowercased all text.
2. **Feature Extraction** — converted cleaned text into numerical vectors using `TfidfVectorizer` (top 5,000 features).
3. **Model** — trained a `LogisticRegression` classifier on the vectorized training data.
4. **Evaluation** — measured performance using accuracy, precision, recall, F1-score, and a confusion matrix.

## Results

| Metric | Score |
|---|---|
| Accuracy | 89.3% |
| Precision (avg) | 0.89 |
| Recall (avg) | 0.89 |
| F1-score (avg) | 0.89 |

The model performs consistently across both classes, with no significant bias toward either positive or negative predictions.

## Tech Stack

- Python
- pandas, NumPy
- scikit-learn (TfidfVectorizer, LogisticRegression, evaluation metrics)

## How to Run

1. Download the dataset from the link above and place `IMDB Dataset.csv` in the project folder.
2. Open `sentiment_analysis.ipynb` in Jupyter Notebook.
3. Run all cells in order.

## Example Prediction

```python
predict_sentiment("This movie was absolutely amazing, I loved it!")
# Output: Positive

predict_sentiment("Terrible film, waste of time.")
# Output: Negative
```

## Future Improvements

- Try deep learning approaches (LSTM, Transformers) for comparison.
- Experiment with additional preprocessing (stemming/lemmatization, stopword removal).
- Deploy the model as a simple web app using Streamlit or Gradio.
