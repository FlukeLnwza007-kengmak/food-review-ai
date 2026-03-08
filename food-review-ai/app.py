import streamlit as st
import requests
from bs4 import BeautifulSoup
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import re
import matplotlib.pyplot as plt
import time

st.set_page_config(page_title="Wongnai Sentiment", layout="wide")

# -----------------------
# CSS STYLE
# -----------------------

st.markdown("""
<style>

.stApp{
    background: linear-gradient(135deg,#ff8c42,#ffb347);
}

/* title */
h1{
    color:white;
    text-align:center;
    font-size:45px;
}

/* input */
.stTextInput input{
    border-radius:12px;
    border:2px solid #ff7a18;
    padding:10px;
}

/* button */
.stButton button{
    background:#ff6b00;
    color:white;
    border:none;
    padding:10px 25px;
    border-radius:12px;
    font-size:18px;
    font-weight:bold;
}

.stButton button:hover{
    background:#ff4500;
}

/* summary card */
.metric-box{
    background:white;
    padding:25px;
    border-radius:15px;
    text-align:center;
    box-shadow:0 4px 15px rgba(0,0,0,0.2);
}

/* review card */
.review-card{
    background:white;
    padding:20px;
    border-radius:15px;
    margin-bottom:15px;
    box-shadow:0 4px 12px rgba(0,0,0,0.15);
}

</style>
""", unsafe_allow_html=True)

# -----------------------
# LOAD MODEL
# -----------------------

MODEL_NAME = "penpitcha/model"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    return tokenizer, model

tokenizer, model = load_model()

# -----------------------
# CLEAN TEXT
# -----------------------

def clean_text(text):

    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)

    return text.strip()

# -----------------------
# SENTIMENT
# -----------------------

def predict_sentiment(text):

    text = clean_text(text)

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)
    pred = torch.argmax(probs).item()

    if pred == 1:
        return "Positive"
    else:
        return "Negative"

# -----------------------
# SCRAPE REVIEWS
# -----------------------

def get_reviews(url):

    headers = {"User-Agent": "Mozilla/5.0"}

    r = requests.get(url, headers=headers)

    soup = BeautifulSoup(r.text, "html.parser")

    reviews = []

    for p in soup.find_all("p"):

        text = p.text.strip()

        if len(text) > 40:
            reviews.append(text)

    return reviews[:50]

# -----------------------
# UI
# -----------------------

st.title("🍜 Wongnai Review Sentiment Analyzer")

st.write("วิเคราะห์รีวิวร้านอาหารจาก Wongnai ด้วย AI")

url = st.text_input("🔗 ใส่ลิงก์ร้าน Wongnai")

if st.button("🚀 วิเคราะห์รีวิว"):

    if url == "":
        st.warning("กรุณาใส่ลิงก์ร้าน")

    else:

        with st.spinner("กำลังดึงรีวิว..."):
            reviews = get_reviews(url)

        results = []

        progress = st.progress(0)

        for i, r in enumerate(reviews):

            sentiment = predict_sentiment(r)

            results.append({
                "Review": r,
                "Sentiment": sentiment
            })

            progress.progress((i+1)/len(reviews))
            time.sleep(0.05)

        df = pd.DataFrame(results)

        pos = len(df[df["Sentiment"] == "Positive"])
        neg = len(df[df["Sentiment"] == "Negative"])

        # -----------------------
        # SUMMARY
        # -----------------------

        st.subheader("📊 สรุปผล")

        col1, col2 = st.columns(2)

        col1.markdown(f"""
        <div class="metric-box">
        <h2>😀 Positive</h2>
        <h1>{pos}</h1>
        </div>
        """, unsafe_allow_html=True)

        col2.markdown(f"""
        <div class="metric-box">
        <h2>😡 Negative</h2>
        <h1>{neg}</h1>
        </div>
        """, unsafe_allow_html=True)

        # -----------------------
        # GRAPH
        # -----------------------

        fig, ax = plt.subplots()

        ax.bar(["Positive","Negative"], [pos,neg])

        ax.set_title("Sentiment Summary")

        st.pyplot(fig)

        # -----------------------
        # REVIEWS
        # -----------------------

        st.subheader("💬 รีวิวทั้งหมด")

        for index,row in df.iterrows():

            if row["Sentiment"] == "Positive":

                st.markdown(
                f"""
                <div class="review-card" style="border-left:6px solid #4CAF50">

                😀 <b>Positive</b><br><br>
                {row["Review"]}

                </div>
                """,
                unsafe_allow_html=True
                )

            else:

                st.markdown(
                f"""
                <div class="review-card" style="border-left:6px solid #f44336">

                😡 <b>Negative</b><br><br>
                {row["Review"]}

                </div>
                """,
                unsafe_allow_html=True
                )