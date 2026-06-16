import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from utils.preprocess import clean_text


print("Loading dataset...")

# Load dataset
df = pd.read_csv("data/fake_job_postings.csv")

print("Dataset Shape:", df.shape)

# Fill missing values
df = df.fillna("")


print("\nCombining text columns...")

# Combine important columns
df["text"] = (
    df["title"]
    + " "
    + df["company_profile"]
    + " "
    + df["description"]
    + " "
    + df["requirements"]
    + " "
    + df["benefits"]
)

print("Cleaning text...")

# Clean text
df["text"] = df["text"].apply(clean_text)


X = df["text"]
y = df["fraudulent"]


print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)


print("Creating TF-IDF vectors...")

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


print("Training Logistic Regression model...")

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)
model.fit(X_train_vec, y_train)


print("\nEvaluating Model...")

predictions = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        predictions
    )
)


print("\nSaving model...")

joblib.dump(
    model,
    "model/fake_job_model.pkl"
)

joblib.dump(
    vectorizer,
    "model/vectorizer.pkl"
)

print("\nModel saved successfully!")