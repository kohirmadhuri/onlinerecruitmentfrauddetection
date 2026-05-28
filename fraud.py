"""
Online Job Fraud Detection — Flask Application
================================================
Full-featured web app with user registration, login, dashboard,
and LSTM-based job posting fraud detection.
"""

import re
import json
import os
from functools import wraps
from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, jsonify
)
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

import user_storage

# ─── Initialize Flask ─────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "fraud_detection_secret_key_2026_secure"

# ─── Model Configuration ─────────────────────────────────────────────────────
MAX_LENGTH = 200  # Must match train_model.py
THRESHOLD = 0.5   # Probability threshold for fraud detection

# ─── Load ML Artifacts ────────────────────────────────────────────────────────
model = None
tokenizer = None

try:
    model = load_model("lstm_model.h5")
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    print("[OK] Loaded lstm_model.h5 and tokenizer.pkl")
except Exception as e:
    print("[WARN] model/tokenizer not loaded:", e)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def clean_text(text):
    """Clean text to match training preprocessing exactly.

    Steps: lowercase -> remove HTML tags -> remove special characters -> collapse whitespace.
    This MUST stay in sync with the clean_text() function in train_model.py.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'<[^>]+>', ' ', text)         # Remove HTML tags
    text = re.sub(r'[^a-z\s]', ' ', text)         # Keep only letters and spaces
    text = re.sub(r'\s+', ' ', text).strip()       # Collapse whitespace
    return text


def predict_fraud(job_description):
    """Run the full prediction pipeline on a job description string.

    Returns:
        tuple: (label_str, confidence_pct)
            - label_str: 'Fraudulent Job' or 'Real Job'
            - confidence_pct: float, confidence percentage (0-100)
    """
    # 1. Clean text (same as training)
    cleaned = clean_text(job_description)

    # 2. Tokenize
    input_sequence = tokenizer.texts_to_sequences([cleaned])

    # 3. Pad (same maxlen and padding direction as training)
    input_padded = pad_sequences(input_sequence, maxlen=MAX_LENGTH, padding='post')

    # 4. Predict probability
    prob = float(model.predict(input_padded, verbose=0)[0][0])

    # 5. Apply threshold
    if prob > THRESHOLD:
        return 'Fraudulent Job', round(prob * 100, 1)
    else:
        return 'Real Job', round((1 - prob) * 100, 1)


def login_required(f):
    """Decorator to protect routes that require authentication."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if "username" not in session:
            flash("Please log in to access this page.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("home.html", current_user=session.get("username"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip()
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("register.html", current_user=None)

        success, message = user_storage.register_user(username, password, full_name, email)
        if success:
            flash(message, "success")
            return redirect(url_for("login"))
        else:
            flash(message, "danger")
            return render_template("register.html", current_user=None)

    return render_template("register.html", current_user=None)


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        success, user_data = user_storage.authenticate_user(username, password)
        if success:
            session["username"] = username.lower()
            session["full_name"] = user_data.get("full_name", username)
            flash(f"Welcome back, {user_data.get('full_name', username)}!", "success")
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid username or password.", "danger")
            return render_template("login.html", current_user=None)

    return render_template("login.html", current_user=session.get("username"))


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("home"))


@app.route("/input", methods=["GET", "POST"])
@login_required
def input_page():
    if request.method == "POST":
        job_description = request.form.get("job_description", "")
        if not job_description.strip():
            flash("Please enter a job description.", "warning")
            return render_template("input.html", current_user=session.get("username"))
        return redirect(url_for("result", description=job_description))
    return render_template("input.html", current_user=session.get("username"))


@app.route("/result", methods=["POST", "GET"])
@login_required
def result():
    import traceback
    try:
        job_description = None

        if request.method == "POST":
            job_description = request.form.get("job_description")
        else:
            job_description = request.args.get("description", "")

        if not job_description or not job_description.strip():
            flash("No job description provided.", "warning")
            return redirect(url_for("input_page"))

        # Check if model is loaded
        if model is None or tokenizer is None:
            flash("Model not loaded. Please ensure lstm_model.h5 and tokenizer.pkl exist.", "danger")
            return redirect(url_for("input_page"))

        # Run prediction pipeline
        prediction_text, confidence = predict_fraud(job_description)

        # Save scan to user's history
        username = session.get("username")
        if username:
            user_storage.add_scan_result(username, job_description, prediction_text, confidence)

        return render_template(
            "result.html",
            prediction=prediction_text,
            confidence=confidence,
            job_description=job_description[:300],
            current_user=username,
        )

    except Exception as e:
        print("[error] Exception in result():", str(e))
        traceback.print_exc()
        flash("An error occurred while processing your request.", "danger")
        return redirect(url_for("input_page"))


@app.route("/dashboard")
@login_required
def dashboard():
    username = session.get("username")
    stats = user_storage.get_user_stats(username)
    user_info = user_storage.get_user_info(username)
    return render_template(
        "dashboard.html",
        stats=stats,
        user_info=user_info,
        current_user=username,
    )


@app.route("/api/user-stats")
@login_required
def api_user_stats():
    """JSON API endpoint for dashboard charts (used by Chart.js)."""
    username = session.get("username")
    stats = user_storage.get_user_stats(username)
    return jsonify(stats)


if __name__ == "__main__":
    app.run(debug=True)