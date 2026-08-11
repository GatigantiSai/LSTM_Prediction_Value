import os
import sqlite3
from functools import wraps

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash

# ------------------------------------------------------------------
# Flask app setup
# ------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-me")

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.db")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


init_db()


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


# ------------------------------------------------------------------
# Train the LSTM next-word model once, at app startup
# ------------------------------------------------------------------
SENTENCES = [
    "I love this movie",
    "I love this book",
    "I like this movie",
    "I like this book",
    "This movie is very good",
    "This movie is very nice",
]

tokenizer = Tokenizer()
tokenizer.fit_on_texts(SENTENCES)

_input_sequences = []
for _sentence in SENTENCES:
    _tokens = tokenizer.texts_to_sequences([_sentence])[0]
    for i in range(1, len(_tokens)):
        _input_sequences.append(_tokens[: i + 1])

MAX_LEN = max(len(seq) for seq in _input_sequences)
_input_sequences = pad_sequences(_input_sequences, maxlen=MAX_LEN, padding="pre")

X = _input_sequences[:, :-1]
y = _input_sequences[:, -1]
VOCAB_SIZE = len(tokenizer.word_index) + 1

model = Sequential(
    [
        Embedding(VOCAB_SIZE, 10),
        LSTM(32),
        Dense(VOCAB_SIZE, activation="softmax"),
    ]
)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X, y, epochs=200, verbose=0)


def predict_next_word(text):
    """Returns (predicted_word, max_probability, [(word, probability), ...] sorted desc)."""
    tokens = tokenizer.texts_to_sequences([text])[0]
    tokens = pad_sequences([tokens], maxlen=MAX_LEN - 1, padding="pre")
    prediction = model.predict(tokens, verbose=0)[0]

    predicted_id = int(np.argmax(prediction))
    max_probability = float(prediction[predicted_id])

    word_probs = []
    predicted_word = None
    for word, index in tokenizer.word_index.items():
        prob = float(prediction[index])
        word_probs.append((word, prob))
        if index == predicted_id:
            predicted_word = word

    word_probs.sort(key=lambda kv: kv[1], reverse=True)
    return predicted_word, max_probability, word_probs


# A couple of example phrases that reliably produce a high-confidence
# prediction with this tiny training set — shown as hints in the UI.
EXAMPLE_PHRASES = ["this movie is very", "i love this", "i like this"]


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------
@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("predict"))
    return redirect(url_for("login"))


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")

        if not username or not password:
            flash("Username and password are required.", "error")
        elif len(password) < 4:
            flash("Password must be at least 4 characters.", "error")
        elif password != confirm:
            flash("Passwords do not match.", "error")
        else:
            conn = get_db()
            existing = conn.execute(
                "SELECT id FROM users WHERE username = ?", (username,)
            ).fetchone()
            if existing:
                flash("That username is already taken.", "error")
                conn.close()
            else:
                conn.execute(
                    "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                    (username, generate_password_hash(password)),
                )
                conn.commit()
                conn.close()
                flash("Account created. Please log in.", "success")
                return redirect(url_for("login"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        conn = get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
        conn.close()

        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            return redirect(url_for("predict"))
        flash("Invalid username or password.", "error")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    result = None
    submitted_text = ""
    if request.method == "POST":
        submitted_text = request.form.get("phrase", "").strip()
        if submitted_text:
            predicted_word, max_probability, word_probs = predict_next_word(submitted_text)
            result = {
                "input": submitted_text,
                "word": predicted_word,
                "probability": round(max_probability * 100, 2),
                "breakdown": [(w, round(p * 100, 2)) for w, p in word_probs],
            }

    return render_template(
        "predict.html",
        result=result,
        submitted_text=submitted_text,
        username=session.get("username"),
        examples=EXAMPLE_PHRASES,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
