import streamlit as st
import PyPDF2
from sentence_transformers import SentenceTransformer, util

st.set_page_config(page_title="AI Resume Screener", layout="wide")
st.title("📄 AI Resume Screener (Advanced)")

# Load model
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# Upload resumes
uploaded_files = st.file_uploader(
    "Upload Resumes (PDF)", type=["pdf"], accept_multiple_files=True
)

# Job description
job_desc = st.text_area("Paste Job Description")

# Extract text
def extract_text_from_pdf(file):
    text = ""
    pdf_reader = PyPDF2.PdfReader(file)
    for page in pdf_reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

# Skill extractor (improved list)
def extract_skills(text):
    skills_list = [
        "python","java","c","c++","html","css","javascript","react","angular",
        "node.js","express","mongodb","sql","mysql","postgresql","firebase",
        "machine learning","deep learning","nlp","data analysis","pandas",
        "numpy","matplotlib","api","rest api","git","github","docker",
        "aws","azure","linux","django","flask"
    ]
    
    text = text.lower()
    return [skill for skill in skills_list if skill in text]

# Keyword match score
def keyword_score(resume_text, job_desc):
    resume_words = set(resume_text.lower().split())
    job_words = set(job_desc.lower().split())

    match = resume_words.intersection(job_words)
    if len(job_words) == 0:
        return 0

    return (len(match) / len(job_words)) * 100

# MAIN
if uploaded_files and job_desc:

    results = []
    job_embedding = model.encode(job_desc, convert_to_tensor=True)
    job_skills = extract_skills(job_desc)

    for file in uploaded_files:
        resume_text = extract_text_from_pdf(file)

        # Semantic score
        resume_embedding = model.encode(resume_text, convert_to_tensor=True)
        sim = util.cos_sim(resume_embedding, job_embedding)
        semantic_score = float(sim[0][0]) * 100

        # Keyword score
        key_score = keyword_score(resume_text, job_desc)

        # Skills
        resume_skills = extract_skills(resume_text)
        missing_skills = [s for s in job_skills if s not in resume_skills]

        # Final score (weighted)
        final_score = (0.7 * semantic_score) + (0.3 * key_score)

        results.append({
            "name": file.name,
            "final": final_score,
            "semantic": semantic_score,
            "keyword": key_score,
            "skills": resume_skills,
            "missing": missing_skills
        })

    # Ranking
    results = sorted(results, key=lambda x: x["final"], reverse=True)

    st.subheader("🏆 Candidate Ranking")

    scores_chart = {}

    for i, res in enumerate(results, start=1):
        st.markdown(f"### {i}. {res['name']}")

        st.progress(int(res["final"]))
        st.success(f"{res['final']:.2f}% Overall Match")

        # Breakdown
        st.write("📊 Score Breakdown:")
        st.write(f"- Semantic Match: {res['semantic']:.2f}%")
        st.write(f"- Keyword Match: {res['keyword']:.2f}%")

        # Skills
        st.write("✅ Skills:", res["skills"])

        if res["missing"]:
            st.write("❌ Missing Skills:", res["missing"])
        else:
            st.write("🎉 No missing skills!")

        scores_chart[res["name"]] = res["final"]

        st.divider()

    # 📊 Chart
    st.subheader("📊 Candidate Comparison")
    st.bar_chart(scores_chart)

# Warnings
elif uploaded_files and not job_desc:
    st.warning("⚠️ Please enter a job description")

elif job_desc and not uploaded_files:
    st.warning("⚠️ Please upload at least one resume")