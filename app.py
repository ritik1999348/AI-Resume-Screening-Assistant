import streamlit as st
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from transformers import pipeline

# =================================================
# Page Config
# =================================================

st.set_page_config(
    page_title="AI Resume Screening Assistant",
    page_icon="📄",
    layout="wide"
)

# =================================================
# Custom CSS — Professional ATS Report Look
# =================================================

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .app-header {
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
    }
    .app-header h1 {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #6C63FF, #00C2A8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .app-header p {
        color: #9aa0a6;
        font-size: 1rem;
    }
    .report-card {
        background: #161a23;
        border: 1px solid #262b36;
        border-radius: 14px;
        padding: 1.3rem 1.5rem;
        margin-bottom: 1rem;
    }
    .report-card h4 {
        margin-top: 0;
        color: #e6e6e6;
        font-size: 1.05rem;
    }
    .skill-pill {
        display: inline-block;
        padding: 0.35rem 0.8rem;
        margin: 0.2rem 0.3rem 0.2rem 0;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .pill-match {
        background: rgba(0, 194, 168, 0.15);
        color: #00C2A8;
        border: 1px solid rgba(0, 194, 168, 0.4);
    }
    .pill-missing {
        background: rgba(255, 82, 82, 0.15);
        color: #ff5252;
        border: 1px solid rgba(255, 82, 82, 0.4);
    }
    .score-wrap {
        text-align: center;
        padding: 1rem 0;
    }
    .score-number {
        font-size: 3.2rem;
        font-weight: 800;
        line-height: 1;
    }
    .score-label {
        color: #9aa0a6;
        font-size: 0.9rem;
        letter-spacing: 1px;
        text-transform: uppercase;
    }
    .rec-badge {
        display: inline-block;
        padding: 0.5rem 1.4rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1rem;
        letter-spacing: 0.5px;
    }
    .rec-hire {
        background: rgba(0, 194, 168, 0.15);
        color: #00C2A8;
        border: 1px solid #00C2A8;
    }
    .rec-maybe {
        background: rgba(255, 193, 7, 0.15);
        color: #ffc107;
        border: 1px solid #ffc107;
    }
    .rec-reject {
        background: rgba(255, 82, 82, 0.15);
        color: #ff5252;
        border: 1px solid #ff5252;
    }
    .stButton>button {
        background: linear-gradient(90deg, #6C63FF, #00C2A8);
        color: white;
        font-weight: 600;
        border-radius: 10px;
        padding: 0.6rem 1.5rem;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

# =================================================
# Header
# =================================================

st.markdown("""
<div class="app-header">
    <h1>📄 AI Resume Screening Assistant</h1>
    <p>Upload a resume, paste the job description, and get an instant ATS-style evaluation</p>
</div>
""", unsafe_allow_html=True)

st.write("")

col_a, col_b = st.columns(2)

with col_a:
    uploaded_file = st.file_uploader("📎 Upload Resume (PDF)", type=["pdf"])

with col_b:
    job_description = st.text_area("🧾 Paste Job Description", height=180)

st.write("")
evaluate_clicked = st.button("🚀 Evaluate Resume", use_container_width=True)

# =================================================
# Helpers
# =================================================

def score_color(score_text):
    try:
        score = int("".join(ch for ch in score_text if ch.isdigit()))
    except ValueError:
        return "#9aa0a6", 0
    if score >= 75:
        return "#00C2A8", score
    elif score >= 50:
        return "#ffc107", score
    else:
        return "#ff5252", score


def render_pills(items_text, css_class):
    items = [i.strip() for i in items_text.split(",") if i.strip()]
    if not items:
        return "<p style='color:#9aa0a6;'>Not Available</p>"
    html = ""
    for item in items:
        html += f"<span class='skill-pill {css_class}'>{item}</span>"
    return html


def render_bullets(text):
    lines = [l.strip("-• ").strip() for l in text.split(".") if l.strip()]
    if not lines:
        return "<p style='color:#9aa0a6;'>Not Available</p>"
    html = "<ul style='margin:0; padding-left:1.1rem;'>"
    for l in lines:
        html += f"<li style='margin-bottom:0.3rem;'>{l}.</li>"
    html += "</ul>"
    return html

# =================================================
# Evaluate
# =================================================

if evaluate_clicked:

    if uploaded_file is None:
        st.warning("Please upload a Resume PDF.")
        st.stop()

    if job_description.strip() == "":
        st.warning("Please enter Job Description.")
        st.stop()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    with st.spinner("📖 Reading resume..."):
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

    with st.spinner("✂️ Splitting into chunks..."):
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        docs = splitter.split_documents(documents)

    with st.spinner("🧠 Building embeddings & vector index..."):
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vector_db = FAISS.from_documents(docs, embeddings)
        retriever = vector_db.as_retriever(search_kwargs={"k": 2})
        retrieved_docs = retriever.invoke(job_description)
        resume = "\n\n".join([doc.page_content for doc in retrieved_docs])

    with st.spinner("🤖 Loading model..."):
        pipe = pipeline(
            task="text-generation",
            model="Qwen/Qwen2.5-0.5B-Instruct",
            max_new_tokens=250,
            do_sample=False,
            return_full_text=False
        )

    prompt = f"""You are an expert ATS Resume Screening Assistant.

Compare ONLY the resume with the Job Description.

Do NOT repeat the Job Description.
Do NOT repeat the Resume.
Return only the final evaluation.

Job Description:
{job_description}

Resume:
{resume}

Return the result EXACTLY in this format:

Match Score:
Matching Skills:
Missing Skills:
Candidate Summary:
Strengths:
Weaknesses:
Hiring Recommendation:

Rules:
- Match Score should be between 0 and 100.
- Matching Skills should be comma separated.
- Missing Skills should be comma separated.
- Candidate Summary should contain only 3-4 lines.
- Strengths should contain 3 bullet points.
- Weaknesses should contain 2 bullet points.
- Hiring Recommendation should be only one of:
Hire
Maybe
Reject
"""

    messages = [{"role": "user", "content": prompt}]

    with st.spinner("📊 Analyzing resume against job description..."):
        result = pipe(messages)

    generated = result[0]["generated_text"]
    output = generated[-1]["content"] if isinstance(generated, list) else str(generated)

    with st.expander("🔍 Debug: Raw Model Output"):
        st.text(output)

    # ------------------------------------------------
    # Parse Output
    # ------------------------------------------------

    sections = {
        "Match Score": "",
        "Matching Skills": "",
        "Missing Skills": "",
        "Candidate Summary": "",
        "Strengths": "",
        "Weaknesses": "",
        "Hiring Recommendation": ""
    }

    current = None
    buffer = {}

    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue

        matched = False
        for key in sections.keys():
            if line.lower().startswith(key.lower()):
                current = key
                value = line[len(key):].replace(":", "").strip()
                buffer[key] = [value] if value else []
                matched = True
                break

        if (not matched) and current:
            buffer.setdefault(current, [])
            buffer[current].append(line)

    for key in sections.keys():
        sections[key] = " ".join(buffer.get(key, []))

    # ------------------------------------------------
    # Render Report
    # ------------------------------------------------

    st.write("")
    st.markdown("## 📊 Resume Evaluation Report")
    st.write("")

    col1, col2 = st.columns([1, 2])

    with col1:
        color, score_val = score_color(sections["Match Score"])
        st.markdown(f"""
        <div class="report-card score-wrap">
            <div class="score-number" style="color:{color};">{score_val if sections['Match Score'] else '—'}</div>
            <div class="score-label">Match Score / 100</div>
        </div>
        """, unsafe_allow_html=True)

        rec_text = sections["Hiring Recommendation"].strip().lower()
        if "hire" == rec_text or rec_text.startswith("hire"):
            rec_class, rec_label = "rec-hire", "✅ Hire"
        elif "maybe" in rec_text:
            rec_class, rec_label = "rec-maybe", "🟡 Maybe"
        elif "reject" in rec_text:
            rec_class, rec_label = "rec-reject", "❌ Reject"
        else:
            rec_class, rec_label = "rec-maybe", sections["Hiring Recommendation"] or "Not Available"

        st.markdown(f"""
        <div class="report-card" style="text-align:center;">
            <h4>🏆 Recommendation</h4>
            <span class="rec-badge {rec_class}">{rec_label}</span>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="report-card">
            <h4>📝 Candidate Summary</h4>
            <p style="color:#d0d3d8; line-height:1.6;">{sections['Candidate Summary'] or 'Not Available'}</p>
        </div>
        """, unsafe_allow_html=True)

        s1, s2 = st.columns(2)
        with s1:
            st.markdown(f"""
            <div class="report-card">
                <h4>✅ Matching Skills</h4>
                {render_pills(sections['Matching Skills'], 'pill-match')}
            </div>
            """, unsafe_allow_html=True)
        with s2:
            st.markdown(f"""
            <div class="report-card">
                <h4>❌ Missing Skills</h4>
                {render_pills(sections['Missing Skills'], 'pill-missing')}
            </div>
            """, unsafe_allow_html=True)

    w1, w2 = st.columns(2)
    with w1:
        st.markdown(f"""
        <div class="report-card">
            <h4>💪 Strengths</h4>
            {render_bullets(sections['Strengths'])}
        </div>
        """, unsafe_allow_html=True)
    with w2:
        st.markdown(f"""
        <div class="report-card">
            <h4>⚠️ Weaknesses</h4>
            {render_bullets(sections['Weaknesses'])}
        </div>
        """, unsafe_allow_html=True)
