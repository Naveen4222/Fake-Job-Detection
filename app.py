import streamlit as st
import joblib

from utils.preprocess import clean_text
from utils.keyword_detector import detect_keywords
from utils.risk_score import calculate_risk_score, risk_level

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Fake Job Detector AI",
    page_icon="🕵️",
    layout="wide"
)

# ---------------- CUSTOM STYLES ----------------
st.markdown("""
    <style>
        .main {
            background-color: #0f172a;
            color: white;
        }
        .stTextArea textarea {
            background-color: #1e293b;
            color: white;
            border-radius: 10px;
        }
        .stButton button {
            background-color: #2563eb;
            color: white;
            border-radius: 8px;
            padding: 0.6rem 1rem;
            font-weight: bold;
        }
        .block-container {
            padding-top: 2rem;
        }
        .card {
            background-color: #1e293b;
            padding: 20px;
            border-radius: 12px;
            margin-top: 15px;
        }
    </style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = joblib.load("model/best_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("🕵️ Fake Job AI")
    st.write("Detect whether a job post is real or fake using ML + NLP.")
    st.divider()
    st.info("✔ ML Model: Trained Classifier\n✔ NLP: TF-IDF Vectorizer\n✔ Risk Scoring System")
    st.caption("Built with Streamlit 🚀")

# ---------------- HEADER ----------------
st.markdown("<h1 style='text-align:center;'>Fake Job Detection System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:gray;'>Paste a job posting and analyze its authenticity</p>", unsafe_allow_html=True)

# ---------------- INPUT ----------------
job_text = st.text_area(
    "📌 Job Description",
    height=220,
    placeholder="Paste job posting here..."
)

# ---------------- ANALYZE BUTTON ----------------
if st.button("🔍 Analyze Job"):

    if not job_text.strip():
        st.warning("Please enter a job description.")
    else:
        cleaned_text = clean_text(job_text)
        vector = vectorizer.transform([cleaned_text])

        prediction = model.predict(vector)[0]
        keywords = detect_keywords(job_text)

        score = calculate_risk_score(
            prediction == 1,
            len(keywords)
        )

        level = risk_level(score)

        st.divider()

        # ---------------- RESULT CARD ----------------
        col1, col2 = st.columns([1, 2])

        with col1:
            if prediction == 1 or score >= 70:
                st.error("⚠️ Fake Job Detected")
            else:
                st.success("✅ Likely Real Job")

            st.metric(label="Risk Score", value=f"{score}/100")

            st.progress(score / 100)

            st.write(f"**Risk Level:** {level}")

        with col2:
            st.markdown("### 📊 Analysis Report")

            st.markdown("<div class='card'>", unsafe_allow_html=True)

            if prediction == 1:
                st.write("🚨 ML model flagged this job as suspicious.")

            if keywords:
                st.write("⚠️ Suspicious keywords detected:")
                for k in keywords:
                    st.write(f"- {k}")

            if prediction == 0 and not keywords:
                st.write("✅ No strong red flags found.")

            st.markdown("</div>", unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("⚡ Powered by Machine Learning + NLP | Fake Job Detection System")