# FashionReview AI

An AI-powered Women's Clothing Review Sentiment Analysis Web Application.

## Project Overview
FashionReview AI analyzes customer reviews and predicts their sentiment as Positive, Negative, or Neutral using Machine Learning.

## Features
- User Registration and Login
- Sentiment Analysis of Customer Reviews
- Positive, Negative and Neutral Predictions
- Personal Dashboard
- Review History
- Delete Review
- Download Analysis Report in CSV Format

## Technologies Used
- Python
- Flask
- SQLite
- HTML
- CSS
- Pandas
- Scikit-learn
- NLTK
- TF-IDF
- Logistic Regression

## Machine Learning Model
- Algorithm: Logistic Regression
- Feature Extraction: TF-IDF
- Accuracy: Approximately 77.28%

Note: Sentiment labels in the training dataset were derived from product ratings.

## How to Run Locally

1. Clone this repository.
2. Install dependencies:

   pip install -r requirements.txt

3. Download NLTK stopwords:

   python -c "import nltk; nltk.download('stopwords')"

4. Run the application:

   python app.py

5. Open http://127.0.0.1:5000 in your browser.

## Developed By
Rukhsana Naaz
