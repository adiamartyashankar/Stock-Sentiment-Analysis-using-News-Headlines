# 📈 Stock Sentiment Predictor — Streamlit App
**21CSE356T — Natural Language Processing | FT3 Project**
Adi Amartya Shankar · RA2311027010001 · AR1 Section

---

## 🚀 How to Run Locally

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Run the app
```bash
streamlit run app.py
```

### Step 3 — Use the app
1. App opens at `http://localhost:8501` in your browser
2. Upload `stock_data.csv` in the sidebar
3. Click **Train Model**
4. Navigate between pages using the sidebar

---

## 🌐 Deploy to Streamlit Community Cloud (Free Public URL)

### Step 1 — Push to GitHub
```bash
git init
git add .
git commit -m "Stock Sentiment Predictor NLP App"
git remote add origin https://github.com/YOUR_USERNAME/stock-sentiment-predictor.git
git push -u origin main
```

### Step 2 — Deploy
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click **New app**
4. Select your repo → branch: `main` → file: `app.py`
5. Click **Deploy** — you get a live public URL in ~2 minutes

---

## 📁 File Structure
```
streamlit_app/
├── app.py              ← Main application
├── requirements.txt    ← Dependencies
└── README.md           ← This file
```

## 📊 Pages
| Page | Description |
|------|-------------|
| 🏠 Overview | Project summary, pipeline diagram, metrics |
| 🔮 Live Predictor | Type any headline → instant sentiment prediction |
| 📊 Dashboard | Confusion matrix, word cloud, distribution charts |
| 📋 Classification Report | Full sklearn metrics breakdown |
