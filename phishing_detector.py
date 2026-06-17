import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


# Load dataset
data = pd.read_csv("emails.csv")

# Convert email text into numerical features
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data["email"])

y = data["label"]

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("Model Accuracy:", accuracy_score(y_test, predictions))

# User input
email = input("\nEnter email text:\n")

email_vector = vectorizer.transform([email])

result = model.predict(email_vector)

print("\nPrediction:", result[0])