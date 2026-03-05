import streamlit as st
import PyPDF2
import string
import nltk
import re
import pandas as pd
import matplotlib.pyplot as plt
import pickle

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# DOWNLOAD NLTK DATA
# -----------------------------
nltk.download('stopwords')
nltk.download('wordnet')

# -----------------------------
# LOAD TRAINED MODEL
# -----------------------------
model = pickle.load(open("trained_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="AI Resume Analyzer Pro", page_icon="🚀", layout="wide")

st.title("🚀 AI Resume Analyzer Pro")
st.caption("Smart ATS Resume Screening with Ranking System")

# -----------------------------
# SKILLS DATABASE
# -----------------------------
skills_list = [
    "python","java","c++","machine learning","deep learning","sql",
    "html","css","javascript","data analysis","tensorflow",
    "pandas","numpy","react","node","nlp","aws","docker"
]

# -----------------------------
# PREPROCESS SETUP
# -----------------------------
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# -----------------------------
# FUNCTIONS
# -----------------------------

def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text


def preprocess_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))

    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]

    return " ".join(words)


def predict_role(text):
    vector = vectorizer.transform([text])
    prediction = model.predict(vector)
    return prediction[0]


def calculate_similarity(resume, jd):
    vec = vectorizer.transform([resume, jd])
    similarity = cosine_similarity(vec[0], vec[1])
    return similarity[0][0] * 100


def extract_skills(text):
    return list(set([skill for skill in skills_list if skill in text]))


def detect_certifications(text):
    keywords = ["certified","aws","google","coursera","udemy"]
    return [word for word in keywords if word in text]


def detect_experience(text):
    years = re.findall(r"\d+\s+year", text)
    internships = re.findall(r"internship|intern", text)
    return len(years) + len(internships)


def detect_competitions(text):
    keywords = ["hackathon","competition","contest","kaggle"]
    return [word for word in keywords if word in text]


def calculate_final_score(similarity, certs, exp, comps):
    score = (
        similarity * 0.6 +
        len(certs) * 5 +
        exp * 5 +
        len(comps) * 5
    )
    return min(score,100)

# -----------------------------
# INPUT SECTION
# -----------------------------
resume_files = st.file_uploader(
    "📂 Upload Multiple Resumes (PDF)",
    type="pdf",
    accept_multiple_files=True
)

jd_text = st.text_area("📝 Paste Job Description")

# -----------------------------
# MAIN LOGIC
# -----------------------------
if resume_files and jd_text:

    jd_clean = preprocess_text(jd_text)

    results = []

    for resume_file in resume_files:

        resume_text = extract_text_from_pdf(resume_file)

        if not resume_text.strip():
            continue

        resume_clean = preprocess_text(resume_text)

        # ML prediction
        predicted_role = predict_role(resume_clean)

        similarity_score = calculate_similarity(resume_clean, jd_clean)

        resume_skills = extract_skills(resume_clean)
        certifications = detect_certifications(resume_clean)
        experience_score = detect_experience(resume_clean)
        competitions = detect_competitions(resume_clean)

        final_score = calculate_final_score(
            similarity_score,
            certifications,
            experience_score,
            competitions
        )

        results.append({
            "Candidate Name": resume_file.name,
            "Predicted Role": predicted_role,
            "Similarity Score": round(similarity_score,2),
            "Skills Found": len(resume_skills),
            "Certifications": len(certifications),
            "Experience Indicators": experience_score,
            "Competitions": len(competitions),
            "Final Score (%)": round(final_score,2)
        })

    # -----------------------------
    # RANKING SYSTEM
    # -----------------------------
    df = pd.DataFrame(results)

    df = df.sort_values(
        by="Final Score (%)",
        ascending=False
    ).reset_index(drop=True)

    df.index = df.index + 1

    st.divider()
    st.subheader("🏆 Candidate Ranking")

    st.dataframe(df, use_container_width=True)

    # -----------------------------
    # TOP CANDIDATE
    # -----------------------------
    top_candidate = df.iloc[0]

    st.success(
        f"🥇 Top Candidate: {top_candidate['Candidate Name']} "
        f"({top_candidate['Predicted Role']}) "
        f"with {top_candidate['Final Score (%)']}%"
    )

    # -----------------------------
    # DOWNLOAD CSV
    # -----------------------------
    csv = df.to_csv(index=True).encode('utf-8')

    st.download_button(
        label="📥 Download Ranking CSV",
        data=csv,
        file_name="ranking_results.csv",
        mime="text/csv"
    )

    # -----------------------------
    # GRAPH COMPARISON
    # -----------------------------
    st.divider()
    st.subheader("📊 Candidate Score Comparison")

    fig = plt.figure()

    plt.bar(df["Candidate Name"], df["Final Score (%)"])
    plt.xticks(rotation=45)

    plt.ylabel("Final Score (%)")
    plt.title("Resume Ranking Comparison")

    st.pyplot(fig)