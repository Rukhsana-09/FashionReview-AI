
from flask import (
    Flask, render_template, request,
    redirect, url_for, session, flash, Response
)
import sqlite3
import joblib
import re
import csv
import io
from datetime import datetime
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash
from nltk.corpus import stopwords

app = Flask(__name__)
import os
app.secret_key = os.environ.get("SECRET_KEY", "local-dev-key-change-before-deployment")

# Load trained ML model
model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

stop_words = set(stopwords.words("english"))
stop_words.discard("not")


# DATABASE CONNECTION
def get_db():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    return conn


# CREATE TABLES
def create_tables():
    conn = get_db()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            review_text TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            confidence REAL,
            created_at TEXT NOT NULL
        )
    """)

    # Add user_id to an older reviews table if necessary
    columns = [
        row["name"]
        for row in conn.execute("PRAGMA table_info(reviews)").fetchall()
    ]

    if "user_id" not in columns:
        conn.execute("ALTER TABLE reviews ADD COLUMN user_id INTEGER")

    conn.commit()
    conn.close()


# LOGIN REQUIRED DECORATOR
def login_required(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login to continue.", "error")
            return redirect(url_for("login"))
        return function(*args, **kwargs)
    return wrapper


# TEXT CLEANING
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)


# HOME PAGE
@app.route("/")
def home():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return render_template("home.html")


# SIGN UP
@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email or not password or not confirm_password:
            flash("Please fill all fields.", "error")

        elif password != confirm_password:
            flash("Passwords do not match.", "error")

        elif len(password) < 8:
            flash("Password must contain at least 8 characters.", "error")

        else:
            conn = get_db()

            existing_user = conn.execute(
                "SELECT id FROM users WHERE email = ?", (email,)
            ).fetchone()

            if existing_user:
                flash("This email is already registered. Please login.", "error")
            else:
                hashed_password = generate_password_hash(password)

                conn.execute("""
                    INSERT INTO users (name, email, password, created_at)
                    VALUES (?, ?, ?, ?)
                """, (
                    name,
                    email,
                    hashed_password,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ))

                conn.commit()
                conn.close()

                flash("Account created successfully! Please login.", "success")
                return redirect(url_for("login"))

            conn.close()

    return render_template("signup.html")


# LOGIN
@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        conn = get_db()

        user = conn.execute(
            "SELECT * FROM users WHERE email = ?", (email,)
        ).fetchone()

        conn.close()

        if user and check_password_hash(user["password"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]

            return redirect(url_for("dashboard"))

        flash("Invalid email or password.", "error")

    return render_template("login.html")


# LOGOUT
@app.route("/logout")
@login_required
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("home"))


# DASHBOARD
@app.route("/dashboard")
@login_required
def dashboard():

    conn = get_db()
    user_id = session["user_id"]

    total = conn.execute(
        "SELECT COUNT(*) FROM reviews WHERE user_id = ?", (user_id,)
    ).fetchone()[0]

    positive = conn.execute(
        "SELECT COUNT(*) FROM reviews WHERE user_id = ? AND sentiment = 'Positive'",
        (user_id,)
    ).fetchone()[0]

    negative = conn.execute(
        "SELECT COUNT(*) FROM reviews WHERE user_id = ? AND sentiment = 'Negative'",
        (user_id,)
    ).fetchone()[0]

    neutral = conn.execute(
        "SELECT COUNT(*) FROM reviews WHERE user_id = ? AND sentiment = 'Neutral'",
        (user_id,)
    ).fetchone()[0]

    recent_reviews = conn.execute("""
        SELECT * FROM reviews
        WHERE user_id = ?
        ORDER BY id DESC LIMIT 5
    """, (user_id,)).fetchall()

    conn.close()

    return render_template(
        "dashboard.html",
        total=total,
        positive=positive,
        negative=negative,
        neutral=neutral,
        recent_reviews=recent_reviews
    )


# REVIEW ANALYZER PAGE
@app.route("/analyzer")
@login_required
def analyzer():
    return render_template("analyzer.html")


# ANALYZE REVIEW
@app.route("/analyze", methods=["POST"])
@login_required
def analyze():

    review = request.form.get("review", "").strip()

    if not review:
        flash("Please enter a review.", "error")
        return redirect(url_for("analyzer"))

    cleaned_review = clean_text(review)

    if not cleaned_review:
        flash("Please enter a meaningful review.", "error")
        return redirect(url_for("analyzer"))

    review_vector = tfidf.transform([cleaned_review])
    prediction = model.predict(review_vector)[0]

    probabilities = model.predict_proba(review_vector)[0]
    confidence = round(float(max(probabilities)) * 100, 2)

    conn = get_db()

    conn.execute("""
        INSERT INTO reviews
        (user_id, review_text, sentiment, confidence, created_at)
        VALUES (?, ?, ?, ?, ?)
    """, (
        session["user_id"],
        review,
        prediction,
        confidence,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()

    return render_template(
        "analyzer.html",
        review=review,
        sentiment=prediction,
        confidence=confidence
    )


# REVIEW HISTORY
@app.route("/history")
@login_required
def history():

    conn = get_db()

    reviews = conn.execute("""
        SELECT * FROM reviews
        WHERE user_id = ?
        ORDER BY id DESC
    """, (session["user_id"],)).fetchall()

    conn.close()

    return render_template("history.html", reviews=reviews)


# DELETE A REVIEW
@app.route("/delete-review/<int:review_id>", methods=["POST"])
@login_required
def delete_review(review_id):

    conn = get_db()

    conn.execute("""
        DELETE FROM reviews
        WHERE id = ? AND user_id = ?
    """, (review_id, session["user_id"]))

    conn.commit()
    conn.close()

    flash("Review deleted successfully.", "success")
    return redirect(url_for("history"))


# DOWNLOAD CSV REPORT
@app.route("/download-report")
@login_required
def download_report():

    conn = get_db()

    reviews = conn.execute("""
        SELECT review_text, sentiment, confidence, created_at
        FROM reviews
        WHERE user_id = ?
        ORDER BY id DESC
    """, (session["user_id"],)).fetchall()

    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "Review", "Sentiment", "Confidence", "Date"
    ])

    for review in reviews:
        writer.writerow([
            review["review_text"],
            review["sentiment"],
            review["confidence"],
            review["created_at"]
        ])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
            "attachment; filename=my_review_report.csv"
        }
    )


if __name__ == "__main__":
    create_tables()
    app.run(debug=True)
