# Nextword — LSTM Next-Word Predictor (Flask web app)

A small Flask web app that wraps your LSTM next-word-prediction model with:
- a **signup page** (creates a user in a local SQLite database, password hashed)
- a **login page** (session-based auth)
- a **predict page** (type a phrase, see the predicted next word + full probability breakdown)

## Run locally (VS Code / terminal)

```bash
cd next_word_app
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000** in your browser. Sign up, log in, then try a phrase like:

- `this movie is very`
- `i love this`
- `i like this`

These give the highest-confidence predictions since they closely match the 6 training sentences.

## Deploy to Render

1. Push this folder to a GitHub repo.
2. In Render, click **New +** → **Web Service**, connect the repo.
   - Render will auto-detect `render.yaml` and configure everything (build command, start command, and a generated `SECRET_KEY`). If it doesn't pick it up automatically, set manually:
     - **Build command:** `pip install -r requirements.txt`
     - **Start command:** `gunicorn app:app --workers 1 --threads 2 --timeout 120`
3. Deploy. First build takes a few minutes (TensorFlow is a large dependency).

### Notes on Render's free tier
- `requirements.txt` uses **`tensorflow-cpu`** instead of `tensorflow` — smaller install, faster build, and sufficient since this model doesn't need a GPU.
- The app trains the tiny LSTM once when the server process starts (a few seconds). `--workers 1` is intentional: with more workers, each one would retrain its own copy in memory, wasting the free tier's limited RAM.
- User accounts are stored in a local SQLite file (`users.db`). Render's free tier has an **ephemeral filesystem** — the file resets on every redeploy. That's fine for a demo; for persistent users in production, swap in Render's managed Postgres and update `get_db()`/`init_db()` in `app.py`.
- Set a real `SECRET_KEY` environment variable in the Render dashboard for production use (the `render.yaml` already generates one for you).

## Project structure

```
next_word_app/
├── app.py              # Flask app: routes, auth, model training + inference
├── requirements.txt
├── Procfile             # gunicorn start command (used by Render/Heroku-style platforms)
├── render.yaml          # Render blueprint (auto-config)
├── templates/
│   ├── base.html
│   ├── login.html
│   ├── signup.html
│   └── predict.html
└── static/
    └── style.css
```
