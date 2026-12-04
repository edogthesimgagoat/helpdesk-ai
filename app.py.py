from pathlib import Path
import hashlib

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ----------------------------
# Page Setup
# ----------------------------
st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎫",
    layout="centered"
)

st.title("HelpDesk AI")

st.write(
    "HelpDesk AI is a beginner machine learning app that classifies "
    "fictional support requests into Technology, Billing, or Account Access."
)


# ----------------------------
# Load Dataset
# ----------------------------
DATA_PATH = Path(__file__).parent / "tickets.csv"

if not DATA_PATH.exists():
    st.error(
        "The tickets.csv file is missing. Please place tickets.csv "
        "in the same folder as app.py."
    )
    st.stop()

try:
    csv_contents = DATA_PATH.read_bytes()
    df = pd.read_csv(DATA_PATH)
except Exception:
    st.error("We couldn't read tickets.csv. Please check the CSV file.")
    st.stop()


# ----------------------------
# Validate Dataset
# ----------------------------
expected_categories = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

if not {"request", "category"}.issubset(df.columns):
    st.error(
        "Invalid dataset: tickets.csv must contain the "
        "'request' and 'category' columns."
    )
    st.stop()

if df[["request", "category"]].isna().any().any():
    st.error(
        "Invalid dataset: requests and categories cannot be missing."
    )
    st.stop()

if (
    df["request"].astype(str).str.strip().eq("").any()
    or df["category"].astype(str).str.strip().eq("").any()
):
    st.error(
        "Invalid dataset: requests and categories cannot be blank."
    )
    st.stop()

category_counts = df["category"].value_counts()

if len(df) != 90 or category_counts.to_dict() != expected_categories:
    st.error(
        "Invalid dataset: the file must contain exactly 90 requests, "
        "with 30 Technology, 30 Billing, and 30 Account Access requests."
    )
    st.stop()


# ----------------------------
# Train and Evaluate Model
# ----------------------------
@st.cache_data
def train_and_evaluate(csv_data):
    data = pd.read_csv(
        pd.io.common.BytesIO(csv_data)
    )

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


model, accuracy, test_count = train_and_evaluate(csv_contents)


# ----------------------------
# Dataset Overview
# ----------------------------
st.subheader("Dataset Overview")

st.write("Your dataset contains 90 fictional support requests.")

counts = df["category"].value_counts()

col1, col2, col3 = st.columns(3)

col1.metric("Technology", counts["Technology"])
col2.metric("Billing", counts["Billing"])
col3.metric("Account Access", counts["Account Access"])


# ----------------------------
# Model Evaluation
# ----------------------------
st.subheader("Model Evaluation")

col1, col2 = st.columns(2)

col1.metric("Test Accuracy", f"{accuracy:.1%}")
col2.metric("Test Examples", test_count)

st.caption(
    "Accuracy measures how often the model correctly classified "
    "the fictional test data. It does not measure confidence in "
    "an individual prediction."
)


# ----------------------------
# Classification Interface
# ----------------------------
st.subheader("Classify a Support Request")

request_text = st.text_area(
    "Enter a support request:",
    height=180,
    placeholder="Example: My laptop keeps freezing when I open applications."
)

if st.button("Classify Request", use_container_width=True):

    if not request_text.strip():
        st.warning("Please enter a support request before classifying.")

    else:
        prediction = model.predict([request_text.strip()])[0]

        st.success("Predicted Category")

        st.markdown(f"### {prediction}")


# ----------------------------
# Examples
# ----------------------------
st.subheader("Example Requests")

st.markdown("""
- **Technology:** My computer keeps crashing when I open applications.
- **Billing:** I was charged twice for my monthly subscription.
- **Account Access:** I forgot my password and cannot sign in.
""")


# ----------------------------
# How It Works
# ----------------------------
st.subheader("How It Works")

st.markdown("""
1. **Dataset:** The app reads the fictional support requests from `tickets.csv`.
2. **Validation:** It checks that the dataset has the correct columns, values, and category counts.
3. **Training:** The requests are split into training and testing data.
4. **TF-IDF:** The text is converted into numerical features based on words.
5. **Logistic Regression:** The model learns patterns from the training requests.
6. **Prediction:** The model predicts a category for the request you enter.
7. **Evaluation:** Test accuracy measures how well the model classified the held-out fictional test requests.
""")

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may still receive a category."
)