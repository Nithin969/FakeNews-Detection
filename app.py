from flask import Flask, request, jsonify
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from flask import render_template


# Download required NLTK data (safe to keep)
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

app = Flask(__name__)

# Load trained model and TF-IDF vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

# Text preprocessing function (same as training)
def preprocess_text(text):
    text = re.sub(r'\W', ' ', str(text))
    text = re.sub(r'\s+', ' ', text)
    text = text.lower()
    words = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    if "text" not in data:
        return jsonify({"error": "No text provided"}), 400

    text = preprocess_text(data["text"])
    text_tfidf = tfidf.transform([text])
    prediction = model.predict(text_tfidf)[0]

    result = "Real News" if prediction == 1 else "Fake News"
    return jsonify({"prediction": result})

@app.route("/predict_ui", methods=["POST"])
def predict_ui():
    news = request.form["news"]
    text = preprocess_text(news)
    text_tfidf = tfidf.transform([text])
    prediction = model.predict(text_tfidf)[0]
    result = "Real News" if prediction == 1 else "Fake News"
    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
