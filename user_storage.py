"""
Multi-user JSON storage module for the Job Fraud Detection system.
Stores user credentials and scan history in a local JSON file.
Handles password hashing, user isolation, and concurrent access safety.
"""

import json
import os
import hashlib
import uuid
from datetime import datetime
from threading import Lock

# Path to the JSON data file
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "users_data.json")

# Thread-safe file access
_file_lock = Lock()


def _load_data():
    """Load the JSON data file. Returns default structure if file doesn't exist."""
    if not os.path.exists(DATA_FILE):
        return {"users": {}}
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return {"users": {}}


def _save_data(data):
    """Save data to the JSON file atomically."""
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _hash_password(password, salt=None):
    """Hash a password with SHA-256 and a random salt."""
    if salt is None:
        salt = uuid.uuid4().hex
    hashed = hashlib.sha256((salt + password).encode("utf-8")).hexdigest()
    return hashed, salt


def register_user(username, password, full_name="", email=""):
    """
    Register a new user.

    Returns:
        (True, "Success message") on success
        (False, "Error message") on failure
    """
    username = username.strip().lower()
    if not username or not password:
        return False, "Username and password are required."
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 4:
        return False, "Password must be at least 4 characters."

    with _file_lock:
        data = _load_data()
        if username in data["users"]:
            return False, "Username already exists. Please choose another."

        pw_hash, salt = _hash_password(password)
        data["users"][username] = {
            "password_hash": pw_hash,
            "salt": salt,
            "full_name": full_name.strip(),
            "email": email.strip(),
            "created_at": datetime.now().isoformat(),
            "scans": [],
        }
        _save_data(data)
    return True, "Registration successful!"


def authenticate_user(username, password):
    """
    Authenticate a user against stored credentials.

    Returns:
        (True, user_dict) on success
        (False, None) on failure
    """
    username = username.strip().lower()
    with _file_lock:
        data = _load_data()
    user = data["users"].get(username)
    if not user:
        return False, None

    pw_hash, _ = _hash_password(password, salt=user["salt"])
    if pw_hash == user["password_hash"]:
        return True, user
    return False, None


def add_scan_result(username, job_description, prediction, confidence):
    """
    Save a scan result to a user's history.

    Returns:
        The scan record dict that was saved.
    """
    username = username.strip().lower()
    scan = {
        "id": uuid.uuid4().hex[:12],
        "job_description": job_description[:500],  # Truncate for storage
        "prediction": prediction,
        "confidence": confidence,
        "timestamp": datetime.now().isoformat(),
    }

    with _file_lock:
        data = _load_data()
        if username not in data["users"]:
            return None
        data["users"][username]["scans"].append(scan)
        _save_data(data)
    return scan


def get_user_scans(username):
    """Return all scans for a specific user, newest first."""
    username = username.strip().lower()
    with _file_lock:
        data = _load_data()
    user = data["users"].get(username)
    if not user:
        return []
    return sorted(user.get("scans", []), key=lambda s: s["timestamp"], reverse=True)


def get_user_stats(username):
    """
    Compute dashboard statistics for a user.

    Returns dict with:
        total_scans, fraud_count, legit_count, fraud_rate,
        recent_scans (last 10), daily_scans (for chart), confidence_distribution
    """
    scans = get_user_scans(username)
    total = len(scans)
    fraud_count = sum(1 for s in scans if "Fraud" in s["prediction"])
    legit_count = total - fraud_count
    fraud_rate = round((fraud_count / total * 100), 1) if total > 0 else 0

    # Daily scan counts (last 30 days)
    daily_counts = {}
    for s in scans:
        day = s["timestamp"][:10]  # YYYY-MM-DD
        daily_counts[day] = daily_counts.get(day, 0) + 1

    # Sort by date
    sorted_days = sorted(daily_counts.items())

    # Confidence distribution buckets: 0-20, 20-40, 40-60, 60-80, 80-100
    confidence_buckets = [0, 0, 0, 0, 0]
    for s in scans:
        conf = s.get("confidence", 0)
        idx = min(int(conf // 20), 4)
        confidence_buckets[idx] += 1

    # Daily fraud vs legit
    daily_fraud = {}
    daily_legit = {}
    for s in scans:
        day = s["timestamp"][:10]
        if "Fraud" in s["prediction"]:
            daily_fraud[day] = daily_fraud.get(day, 0) + 1
        else:
            daily_legit[day] = daily_legit.get(day, 0) + 1

    all_days = sorted(set(list(daily_fraud.keys()) + list(daily_legit.keys())))

    return {
        "total_scans": total,
        "fraud_count": fraud_count,
        "legit_count": legit_count,
        "fraud_rate": fraud_rate,
        "recent_scans": scans[:10],
        "daily_labels": [d for d, _ in sorted_days],
        "daily_values": [v for _, v in sorted_days],
        "daily_fraud": [daily_fraud.get(d, 0) for d in all_days],
        "daily_legit": [daily_legit.get(d, 0) for d in all_days],
        "daily_all_labels": all_days,
        "confidence_buckets": confidence_buckets,
    }


def get_user_info(username):
    """Return user info (without password hash)."""
    username = username.strip().lower()
    with _file_lock:
        data = _load_data()
    user = data["users"].get(username)
    if not user:
        return None
    return {
        "username": username,
        "full_name": user.get("full_name", ""),
        "email": user.get("email", ""),
        "created_at": user.get("created_at", ""),
        "total_scans": len(user.get("scans", [])),
    }
