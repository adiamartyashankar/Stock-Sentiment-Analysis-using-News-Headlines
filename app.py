import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay,
                              precision_score, recall_score, f1_score)
from wordcloud import WordCloud
import io

# ── Page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Sentiment Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Download NLTK data ───────────────────────────────────────
@st.cache_resource
def download_nltk():
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("punkt_tab", quiet=True)

download_nltk()

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600;700&display=swap');

/* Dark theme overrides */
.stApp { background-color: #0f0f1a; }
section[data-testid="stSidebar"] { background-color: #0a0d1a; border-right: 1px solid #1a2040; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #1a1a2e;
    border: 1px solid #333355;
    border-radius: 8px;
    padding: 16px;
}

/* Headings */
h1, h2, h3 { color: #ffffff !important; }

/* Pill badges */
.badge-pos { background:#003d20; color:#00e676; padding:4px 12px; border-radius:4px; font-family:'IBM Plex Mono',monospace; font-size:13px; font-weight:700; }
.badge-neg { background:#3d0008; color:#ff4455; padding:4px 12px; border-radius:4px; font-family:'IBM Plex Mono',monospace; font-size:13px; font-weight:700; }
.badge-neu { background:#003040; color:#00d4ff; padding:4px 12px; border-radius:4px; font-family:'IBM Plex Mono',monospace; font-size:13px; font-weight:700; }

.pred-box {
    background: #1a1a2e;
    border: 1px solid #333355;
    border-radius: 10px;
    padding: 20px 24px;
    margin-top: 12px;
}
.pred-headline { font-family:'IBM Plex Mono',monospace; font-size:13px; color:#8892b0; margin-bottom:8px; }
.pred-result { font-family:'IBM Plex Mono',monospace; font-size:15px; color:#ffffff; margin-top:6px; }
.conf-bar-wrap { background:#333355; border-radius:4px; height:8px; margin-top:8px; }
.conf-bar { height:8px; border-radius:4px; }

/* Info box */
.info-box { background:#0a0d1a; border:1px solid #1a2040; border-left:3px solid #00d4ff; border-radius:4px; padding:12px 16px; margin:8px 0; font-size:13px; color:#8892b0; }
</style>
""", unsafe_allow_html=True)

# ── Session state ────────────────────────────────────────────
if "model" not in st.session_state:
    st.session_state.model = None
if "tfidf" not in st.session_state:
    st.session_state.tfidf = None
if "trained" not in st.session_state:
    st.session_state.trained = False
if "metrics" not in st.session_state:
    st.session_state.metrics = {}
if "df" not in st.session_state:
    st.session_state.df = None

# ── Preprocessing ────────────────────────────────────────────
@st.cache_resource
def get_nlp_tools():
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer

stop_words, lemmatizer = get_nlp_tools()

def preprocess(text):
    """
    NLP Preprocessing Pipeline:
    1. Lowercase
    2. Tokenise (word_tokenize)
    3. Remove non-alphabetic tokens
    4. Remove stop words
    5. Lemmatise
    """
    tokens = word_tokenize(str(text).lower())
    tokens = [lemmatizer.lemmatize(t) for t in tokens
              if t.isalpha() and t not in stop_words]
    return " ".join(tokens)

def load_and_clean(df):
    # Dataset has no header: columns are [sentiment, text]
    df.columns = ['sentiment', 'text']
    df = df[['text', 'sentiment']].dropna()
    df['sentiment'] = df['sentiment'].str.strip().str.lower()
    return df

def train_model(df):
    df["clean_text"] = df["text"].apply(preprocess)

    # TF-IDF: bigrams, 3000 features
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X = tfidf.fit_transform(df["clean_text"])
    y = df["sentiment"]

    # 80/20 stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred)*100, 1),
        "precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0)*100, 1),
        "recall":    round(recall_score(y_test, y_pred, average="weighted", zero_division=0)*100, 1),
        "f1":        round(f1_score(y_test, y_pred, average="weighted", zero_division=0)*100, 1),
        "train_size": X_train.shape[0],
        "test_size":  X_test.shape[0],
        "report":     classification_report(y_test, y_pred),
        "y_test":     y_test,
        "y_pred":     y_pred,
        "classes":    model.classes_,
        "cm":         confusion_matrix(y_test, y_pred, labels=model.classes_),
    }
    return model, tfidf, df, metrics

def predict_headline(headline, model, tfidf):
    clean = preprocess(headline)
    vec   = tfidf.transform([clean])
    pred  = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    conf  = proba.max() * 100
    classes = model.classes_
    proba_dict = {c: round(p*100, 1) for c, p in zip(classes, proba)}
    return pred, conf, proba_dict

# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📈 Stock Sentiment Predictor")
    st.markdown("*21CSE356T — NLP Project*")
    st.markdown("---")

    st.markdown("### 1️⃣ Upload Dataset")
    st.markdown('<div class="info-box">Download from Kaggle → search <b>Financial News Sentiment (ankurzing)</b> → upload the CSV here.</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload stock_data.csv", type=["csv"])

    if uploaded:
        st.success(f"✓ {uploaded.name} uploaded")
        if st.button("🚀 Train Model", use_container_width=True, type="primary"):
            with st.spinner("Preprocessing and training..."):
                try:
                    df_raw = pd.read_csv(uploaded, encoding="latin-1", header=None)
                    df_clean = load_and_clean(df_raw)
                    model, tfidf, df_processed, metrics = train_model(df_clean)
                    st.session_state.model   = model
                    st.session_state.tfidf   = tfidf
                    st.session_state.trained = True
                    st.session_state.metrics = metrics
                    st.session_state.df      = df_processed
                    st.success(f"✓ Trained! Accuracy: {metrics['accuracy']}%")
                except Exception as e:
                    st.error(f"Error: {e}")

    st.markdown("---")
    st.markdown("### 2️⃣ Navigate")
    page = st.radio("", ["🏠 Overview", "🔮 Live Predictor", "📊 Dashboard", "📋 Classification Report"],
                    label_visibility="collapsed")

    st.markdown("---")
    st.markdown("**Adi Amartya Shankar**")
    st.markdown("RA2311027010001 · AR1")
    st.markdown("*21CSE356T — NLP*")

# ═══════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("📈 Stock Sentiment Predictor")
    st.markdown("*An end-to-end NLP pipeline that classifies financial news headlines into positive, negative, and neutral sentiment.*")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**Problem**\n\nStock models ignore news language that moves prices before numeric signals appear.")
    with col2:
        st.warning("**Approach**\n\nNLP pipeline: Tokenise → Stop Words → Lemmatise → TF-IDF → Logistic Regression.")
    with col3:
        st.success("**Output**\n\nSentiment label (Positive / Negative / Neutral) + confidence % for any headline.")

    st.markdown("### 🔄 NLP Pipeline")
    steps = ["📰 Raw Headline","🔡 Tokenise","🧹 Stop Words","🌱 Lemmatise","📊 TF-IDF","🤖 Classifier","📈 Prediction"]
    cols = st.columns(len(steps))
    for col, step in zip(cols, steps):
        col.markdown(f"<div style='text-align:center;background:#1a1a2e;border:1px solid #333355;border-radius:6px;padding:10px 4px;font-size:12px;color:#d8e0f0;'>{step}</div>", unsafe_allow_html=True)

    st.markdown("### 🛠️ Technology Stack")
    c1,c2,c3,c4,c5 = st.columns(5)
    for col, tech in zip([c1,c2,c3,c4,c5],["🐍 Python","📚 NLTK","🤖 Scikit-learn","🐼 Pandas","📊 Matplotlib"]):
        col.markdown(f"<div style='text-align:center;background:#1a1a2e;border:1px solid #333355;border-radius:6px;padding:8px;font-size:13px;color:#f39c12;font-family:monospace;'>{tech}</div>", unsafe_allow_html=True)

    if not st.session_state.trained:
        st.markdown("---")
        st.warning("⬅️ Upload your dataset and click **Train Model** in the sidebar to get started.")
    else:
        st.markdown("---")
        st.success("✅ Model is trained and ready. Navigate using the sidebar.")
        m = st.session_state.metrics
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Accuracy",  f"{m['accuracy']}%")
        c2.metric("Precision", f"{m['precision']}%")
        c3.metric("Recall",    f"{m['recall']}%")
        c4.metric("F1 Score",  f"{m['f1']}%")

# ═══════════════════════════════════════════════════════════════
# PAGE: LIVE PREDICTOR
# ═══════════════════════════════════════════════════════════════
elif page == "🔮 Live Predictor":
    st.title("🔮 Live Sentiment Predictor")
    st.markdown("Type any financial headline and the model predicts its sentiment in real time.")
    st.markdown("---")

    if not st.session_state.trained:
        st.warning("⬅️ Please upload the dataset and train the model first.")
    else:
        # Single prediction
        st.markdown("### ✍️ Enter a Headline")
        headline = st.text_input("", placeholder="e.g. Apple reports record-breaking quarterly profit...")

        if st.button("Predict", type="primary", use_container_width=False) and headline.strip():
            pred, conf, proba_dict = predict_headline(
                headline, st.session_state.model, st.session_state.tfidf)

            badge_class = "badge-pos" if pred=="positive" else ("badge-neg" if pred=="negative" else "badge-neu")
            arrow = "↑" if pred=="positive" else ("↓" if pred=="negative" else "→")
            color = "#00e676" if pred=="positive" else ("#ff4455" if pred=="negative" else "#00d4ff")

            st.markdown(f"""
            <div class="pred-box">
                <div class="pred-headline">"{headline}"</div>
                <span class="{badge_class}">{pred.upper()} {arrow}</span>
                <div class="pred-result">Confidence: <span style="color:{color};">{conf:.1f}%</span></div>
                <div class="conf-bar-wrap"><div class="conf-bar" style="width:{conf}%;background:{color};"></div></div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### Probability Breakdown")
            prob_cols = st.columns(len(proba_dict))
            colors_map = {"positive":"#00e676","negative":"#ff4455","neutral":"#00d4ff"}
            for col, (cls, prob) in zip(prob_cols, proba_dict.items()):
                col.metric(cls.capitalize(), f"{prob}%")

        st.markdown("---")
        st.markdown("### 📋 Batch Demo — Pre-loaded Headlines")
        demo_headlines = [
            'Apple reports record breaking quarterly profit',
            'Company faces massive lawsuit over data breach',
            'Market remains stable amid global uncertainty',
            'Tesla recalls 200000 vehicles over safety flaw',
            'Fed signals interest rate cut in next quarter',
            'Amazon acquires major logistics firm for expansion',
            'Oil prices plummet amid oversupply concerns',
        ]
        for h in demo_headlines:
            pred, conf, _ = predict_headline(h, st.session_state.model, st.session_state.tfidf)
            arrow  = "↑" if pred=="positive" else ("↓" if pred=="negative" else "→")
            color  = "#00e676" if pred=="positive" else ("#ff4455" if pred=="negative" else "#00d4ff")
            badge  = "badge-pos" if pred=="positive" else ("badge-neg" if pred=="negative" else "badge-neu")
            c1, c2 = st.columns([4,1])
            c1.markdown(f"<div style='font-family:monospace;font-size:13px;color:#d8e0f0;padding:6px 0;'>{h}</div>", unsafe_allow_html=True)
            c2.markdown(f"<span class='{badge}'>{pred.upper()} {arrow} {conf:.0f}%</span>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════════
elif page == "📊 Dashboard":
    st.title("📊 Analysis Dashboard")
    st.markdown("---")

    if not st.session_state.trained:
        st.warning("⬅️ Please upload the dataset and train the model first.")
    else:
        df    = st.session_state.df
        m     = st.session_state.metrics
        model = st.session_state.model
        tfidf = st.session_state.tfidf

        palette = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#3498db"}
        counts  = df["sentiment"].value_counts()
        colors  = [palette.get(s, "#95a5a6") for s in counts.index]

        fig = plt.figure(figsize=(18, 12), facecolor="#0f0f1a")
        fig.suptitle("Stock Sentiment Predictor — NLP Analysis Dashboard",
                     fontsize=18, fontweight="bold", color="white", y=0.98)

        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

        # Plot 1: Sentiment Distribution
        ax1 = fig.add_subplot(gs[0, 0])
        bars = ax1.bar(counts.index, counts.values, color=colors, edgecolor="#0f0f1a")
        ax1.set_title("Sentiment Distribution", color="white", fontsize=12, pad=10)
        ax1.set_facecolor("#1a1a2e")
        ax1.tick_params(colors="white")
        ax1.spines[:].set_color("#333355")
        for bar, val in zip(bars, counts.values):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                     str(val), ha="center", color="white", fontsize=9)

        # Plot 2: Confusion Matrix
        ax2 = fig.add_subplot(gs[0, 1])
        disp = ConfusionMatrixDisplay(confusion_matrix=m["cm"], display_labels=m["classes"])
        disp.plot(ax=ax2, colorbar=False, cmap="Blues")
        ax2.set_title("Confusion Matrix", color="white", fontsize=12, pad=10)
        ax2.set_facecolor("#1a1a2e")
        ax2.tick_params(colors="white")
        ax2.xaxis.label.set_color("white")
        ax2.yaxis.label.set_color("white")

        # Plot 3: Top TF-IDF Features
        ax3 = fig.add_subplot(gs[0, 2])
        feature_names = tfidf.get_feature_names_out()
        top_idx = np.argsort(model.coef_[0])[-10:]
        ax3.barh([feature_names[i] for i in top_idx],
                 [model.coef_[0][i] for i in top_idx], color="#f39c12")
        ax3.set_title(f"Top Features ({m['classes'][0]})", color="white", fontsize=12, pad=10)
        ax3.set_facecolor("#1a1a2e")
        ax3.tick_params(colors="white")
        ax3.spines[:].set_color("#333355")

        # Plot 4: Word Cloud (positive headlines)
        ax4 = fig.add_subplot(gs[1, 0:2])
        pos_text = " ".join(df[df["sentiment"] == "positive"]["clean_text"].tolist())
        if not pos_text.strip():
            pos_text = " ".join(df["clean_text"].tolist())
        wc = WordCloud(width=800, height=300, background_color="#1a1a2e",
                       colormap="YlGn", max_words=80).generate(pos_text)
        ax4.imshow(wc, interpolation="bilinear")
        ax4.axis("off")
        ax4.set_title("Word Cloud — Positive Sentiment Headlines", color="white", fontsize=12, pad=10)

        # Plot 5: Metrics Summary
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.set_facecolor("#1a1a2e")
        ax5.axis("off")
        metrics_display = [
            ("Accuracy",   f"{m['accuracy']}%"),
            ("Precision",  f"{m['precision']}%"),
            ("Recall",     f"{m['recall']}%"),
            ("F1 Score",   f"{m['f1']}%"),
            ("Train Size", str(m['train_size'])),
            ("Test Size",  str(m['test_size'])),
        ]
        ax5.text(0.5, 0.95, "Model Metrics", ha="center", va="top",
                 fontsize=13, fontweight="bold", color="white", transform=ax5.transAxes)
        for i, (label, val) in enumerate(metrics_display):
            y_pos = 0.78 - i * 0.13
            ax5.text(0.15, y_pos, label, fontsize=10, color="#aaaacc", transform=ax5.transAxes)
            ax5.text(0.75, y_pos, val, fontsize=11, fontweight="bold",
                     color="#f39c12", transform=ax5.transAxes, ha="center")

        st.pyplot(fig)
        plt.close()

        # Download button
        buf = io.BytesIO()
        fig2 = plt.figure(figsize=(18, 12), facecolor="#0f0f1a")
        fig2.suptitle("Stock Sentiment Predictor — NLP Analysis Dashboard",
                      fontsize=18, fontweight="bold", color="white", y=0.98)
        gs2 = gridspec.GridSpec(2, 3, figure=fig2, hspace=0.45, wspace=0.35)

        ax1b = fig2.add_subplot(gs2[0, 0])
        ax1b.bar(counts.index, counts.values, color=colors, edgecolor="#0f0f1a")
        ax1b.set_title("Sentiment Distribution", color="white", fontsize=12, pad=10)
        ax1b.set_facecolor("#1a1a2e"); ax1b.tick_params(colors="white"); ax1b.spines[:].set_color("#333355")

        ax2b = fig2.add_subplot(gs2[0, 1])
        ConfusionMatrixDisplay(confusion_matrix=m["cm"], display_labels=m["classes"]).plot(ax=ax2b, colorbar=False, cmap="Blues")
        ax2b.set_title("Confusion Matrix", color="white", fontsize=12, pad=10)
        ax2b.set_facecolor("#1a1a2e"); ax2b.tick_params(colors="white")

        ax3b = fig2.add_subplot(gs2[0, 2])
        ax3b.barh([feature_names[i] for i in top_idx], [model.coef_[0][i] for i in top_idx], color="#f39c12")
        ax3b.set_title(f"Top Features ({m['classes'][0]})", color="white", fontsize=12, pad=10)
        ax3b.set_facecolor("#1a1a2e"); ax3b.tick_params(colors="white"); ax3b.spines[:].set_color("#333355")

        ax4b = fig2.add_subplot(gs2[1, 0:2])
        ax4b.imshow(wc, interpolation="bilinear"); ax4b.axis("off")
        ax4b.set_title("Word Cloud — Positive Sentiment Headlines", color="white", fontsize=12, pad=10)

        ax5b = fig2.add_subplot(gs2[1, 2])
        ax5b.set_facecolor("#1a1a2e"); ax5b.axis("off")
        ax5b.text(0.5, 0.95, "Model Metrics", ha="center", va="top", fontsize=13, fontweight="bold", color="white", transform=ax5b.transAxes)
        for i, (label, val) in enumerate(metrics_display):
            y_pos = 0.78 - i * 0.13
            ax5b.text(0.15, y_pos, label, fontsize=10, color="#aaaacc", transform=ax5b.transAxes)
            ax5b.text(0.75, y_pos, val, fontsize=11, fontweight="bold", color="#f39c12", transform=ax5b.transAxes, ha="center")

        fig2.savefig(buf, dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
        plt.close(fig2)
        st.download_button("⬇️ Download Dashboard PNG", buf.getvalue(),
                           file_name="sentiment_dashboard.png", mime="image/png")

# ═══════════════════════════════════════════════════════════════
# PAGE: CLASSIFICATION REPORT
# ═══════════════════════════════════════════════════════════════
elif page == "📋 Classification Report":
    st.title("📋 Classification Report")
    st.markdown("---")

    if not st.session_state.trained:
        st.warning("⬅️ Please upload the dataset and train the model first.")
    else:
        m = st.session_state.metrics
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Accuracy",  f"{m['accuracy']}%")
        c2.metric("Precision", f"{m['precision']}%")
        c3.metric("Recall",    f"{m['recall']}%")
        c4.metric("F1 Score",  f"{m['f1']}%")

        st.markdown("### Full Report")
        st.code(m["report"], language="text")

        st.markdown("### What These Metrics Mean")
        st.markdown("""
| Metric | Definition |
|--------|------------|
| **Accuracy** | % of all headlines correctly classified |
| **Precision** | Of all headlines predicted positive, how many actually were? Measures false positives. |
| **Recall** | Of all actual positive headlines, how many did the model catch? Measures false negatives. |
| **F1 Score** | Harmonic mean of precision and recall — the balanced overall score |
| **Support** | Number of actual samples per class in the test set |
        """)
