import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import pickle




# Download NLTK data (run once)
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')


# Load datasets
true_news = pd.read_csv("True.csv")
fake_news = pd.read_csv("Fake.csv")

# Add labels
true_news["label"] = 1   # Real
fake_news["label"] = 0   # Fake

# Combine datasets
data = pd.concat([true_news, fake_news], ignore_index=True)

# Text preprocessing function
def preprocess_text(text):
    text = re.sub(r'\W', ' ', str(text))     # Remove special characters
    text = re.sub(r'\s+', ' ', text)         # Remove extra spaces
    text = text.lower()                      # Convert to lowercase
    words = word_tokenize(text)              # Tokenize
    stop_words = set(stopwords.words('english'))
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

# Apply preprocessing on text column
data["text"] = data["text"].apply(preprocess_text)

# Check result
print("Text preprocessing completed")
print(data["text"].head())

# Split data into features and labels
X = data["text"]
y = data["label"]

# TF-IDF Vectorization
tfidf = TfidfVectorizer(max_df=0.7)
X_tfidf = tfidf.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

print("TF-IDF transformation completed")
print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Save the model and vectorizer
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("Model and TF-IDF vectorizer saved successfully")
