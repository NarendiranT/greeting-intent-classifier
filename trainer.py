from pathlib import Path

import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent

# Load the dataset
file_path = BASE_DIR / 'greeting_dataset.csv'
greeting_data = pd.read_csv(file_path)

# Display the first few rows of the dataset
greeting_data.head()

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Preprocess the text data
vectorizer = CountVectorizer()

X = vectorizer.fit_transform(greeting_data['Sentence'])
y = greeting_data['Label']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a logistic regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

model_path = BASE_DIR / 'greeting_model.pkl'
vectorizer_path = BASE_DIR / 'vectorizer.pkl'

joblib.dump(model, model_path)
joblib.dump(vectorizer, vectorizer_path)
