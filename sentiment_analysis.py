import joblib
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
nltk.download('stopwords')
df = pd.read_csv("Womens Clothing E-Commerce Reviews.csv")
print("Dataset Loaded successfully!")
print(df.head())
#check missing Value
print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicate Records:")
print(df.duplicated().sum())
missing = df.isnull().sum()
print("\nComplete Missing Values Report:")
print(missing[missing >
0].sort_values(ascending=False))
df = df.dropna(subset=["Review Text"]).copy()
print("\nAfter removing missing reviews:")
print("New dataset shape:", df.shape)
print("\nRemaining missing reviews:")
print(df["Review Text"].isnull().sum())
# clean extra spaces from reviews
df["Review Text Clean"] = df["Review Text"].str.strip()
#check cleaned reviews
print("\nOriginal Review:")
print(df["Review Text"].head())
print("\nCleaned Review:")
print(df["Review Text Clean"].head())
# save cleaned dataset
df.to_csv("cleaned_reviews.csv", index=False)
print("\nCleaned dataset saved successfully!")
# Check rating values
print("\nRating Distribution:")
print(df["Rating"].value_counts().sort_index())
print("\nRating Distribution:")
print(df["Rating"].value_counts().sort_index())
# Create Sentiment Labels
df["Sentiment"] = df["Rating"].map({
    1: "Negative",
    2: "Negative",
    3: "Neutral",
    4: "Positive",
    5: "Positive"
})

# Remove rows where sentiment is missing
df = df.dropna(subset=["Sentiment"])

# Check sentiment counts
print("\nSentiment Distribution:")
print(df["Sentiment"].value_counts())

# View reviews with sentiment
print("\nReviews with Sentiment:")
print(df[["Review Text Clean", "Rating", "Sentiment"]].head())
import re

# Convert reviews into lowercase
df["Review Text Clean"] = df["Review Text Clean"].str.lower()

# Remove special characters and numbers
df["Review Text Clean"] = df["Review Text Clean"].apply(
    lambda text: re.sub(r"[^a-zA-Z\s]", "", text)
)

# Remove extra spaces
df["Review Text Clean"] = df["Review Text Clean"].str.strip()

print("\nCleaned Reviews:")
print(df[["Review Text Clean", "Sentiment"]].head())
import re

# Convert reviews into lowercase
df["Review Text Clean"] = df["Review Text Clean"].str.lower()

# Remove special characters and numbers
df["Review Text Clean"] = df["Review Text Clean"].apply(
    lambda text: re.sub(r"[^a-zA-Z\s]", "", text)
)

# Remove extra spaces
df["Review Text Clean"] = df["Review Text Clean"].str.strip()

print("\nCleaned Reviews:")
print(df[["Review Text Clean", "Sentiment"]].head())
# Get English stopwords
stop_words = set(stopwords.words('english'))

# Keep the word "not" because it changes sentiment
stop_words.discard("not")

# Remove stopwords from reviews
df["Review Text Clean"] = df["Review Text Clean"].apply(
    lambda text: " ".join(
        word for word in text.split() if word not in stop_words
    )
)

print("\nReviews After Stopwords Removal:")
print(df[["Review Text Clean", "Sentiment"]].head())
# Convert text into numerical values using TF-IDF
tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(df["Review Text Clean"])

# Target variable
y = df["Sentiment"]

print("\nTF-IDF Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)
# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# Create Machine Learning Model
model = LogisticRegression(max_iter=1000, class_weight="balanced")

# Train the model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# Make predictions
y_pred = model.predict(X_test)

# Check model performance
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# Save trained model
joblib.dump(model, "sentiment_model.pkl")

# Save TF-IDF vectorizer
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("\nModel and Vectorizer Saved Successfully!")