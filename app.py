from pathlib import Path
import os
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

DATA_FOLDERS = {
    "clinical_guidelines": Path("data/clinical_guidelines"),
    "research_papers":     Path("data/research_papers"),
    "treatment_protocols": Path("data/treatment_protocols"),
}

# ── PDF LOADING ───────────────────────────────────────────────────────────────
def read_pdfs_from_folder(source_type, folder_path):
    docs = []
    for pdf_path in folder_path.glob("*.pdf"):
        try:
            reader = PdfReader(str(pdf_path))
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                if text:
                    docs.append({"source_type": source_type,
                                  "file_name": pdf_path.name,
                                  "page": page_num, "text": text})
        except Exception:
            pass
    return docs

@st.cache_data
def load_all_documents():
    all_docs = []
    for source_type, folder_path in DATA_FOLDERS.items():
        if folder_path.exists():
            all_docs.extend(read_pdfs_from_folder(source_type, folder_path))
    return all_docs

def is_useful_text(text):
    words = text.split()
    if len(words) < 40:
        return False
    letters = sum(c.isalpha() for c in text)
    return len(text) > 0 and (letters / len(text)) >= 0.45

def split_into_chunks(text, chunk_size=900, overlap=150):
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start + chunk_size].strip()
        if is_useful_text(chunk):
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def clean_text(text):
    return " ".join(text.split())

@st.cache_data
def create_chunks(documents):
    all_chunks = []
    for doc in documents:
        for i, chunk_text in enumerate(split_into_chunks(doc["text"]), 1):
            all_chunks.append({**doc, "chunk_number": i, "text": clean_text(chunk_text)})
    return all_chunks

def expand_question(question):
    q, ql = question, question.lower()
    if any(w in ql for w in ["diabetes","type 2","glycaemic","glucose","hba1c"]):
        q += " type 2 diabetes medicines metformin SGLT-2 GLP-1 DPP-4 sulfonylurea insulin HbA1c"
    if any(w in ql for w in ["hypertension","blood pressure"]):
        q += " hypertension ACE inhibitors ARBs calcium channel blockers thiazide"
    return q

def filter_by_source(chunks, selected_source):
    if selected_source == "All sources":
        return chunks
    source_map = {
        "Clinical guidelines": "clinical_guidelines",
        "Research papers":     "research_papers",
        "Treatment protocols": "treatment_protocols",
    }
    return [c for c in chunks if c["source_type"] == source_map.get(selected_source, "")]

def search_chunks(question, chunks, selected_source, top_k=5):
    pool = filter_by_source(chunks, selected_source)
    if not pool:
        return []
    texts = [c["text"] for c in pool]
    vec   = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vecs  = vec.fit_transform(texts)
    qvec  = vec.transform([expand_question(question)])
    sims  = cosine_similarity(qvec, vecs).flatten()
    top_i = sims.argsort()[-top_k:][::-1]
    return [{"score": float(sims[i]), **pool[i]} for i in top_i if sims[i] >= 0.10]

def generate_llm_answer(question, results):
    context = "\n\n".join(
        f"[Source {i+1}: {r['file_name']}, Page {r['page']}]\n{r['text'][:700]}"
        for i, r in enumerate(results[:4]))
    prompt = f"""You are a clinical knowledge assistant. Answer ONLY from the evidence below.
Cite facts as [Source N]. Use clear headings. End with a safety note.

QUESTION: {question}

EVIDENCE:
{context}

Answer:"""
    try:
        r = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.15, max_tokens=900)
        return r.choices[0].message.content
    except Exception as e:
        return f"LLM Error: {str(e)}"

def extract_treatment_terms(results):
    combined = " ".join(r["text"].lower() for r in results)
    terms = {
        "Metformin": ["metformin"],
        "SGLT-2 inhibitors": ["sglt-2","sglt2"],
        "GLP-1 agonists": ["glp-1"],
        "DPP-4 inhibitors": ["dpp-4"],
        "Sulfonylureas": ["sulfonylurea","sulphonylurea"],
        "Pioglitazone": ["pioglitazone"],
        "Human insulin": ["human insulin","nph insulin"],
        "Insulin analogues": ["insulin analogue"],
        "ACE inhibitors": ["ace inhibitor"],
        "ARBs": ["angiotensin receptor blocker"],
        "Calcium channel blockers": ["calcium channel blocker"],
        "Thiazides": ["thiazide"],
    }
    return [name for name, keys in terms.items() if any(k in combined for k in keys)]

def calculate_confidence(results):
    if not results:
        return "Low", "No matching evidence found."
    s, n = results[0]["score"], len(results)
    srcs = len(set(r["source_type"] for r in results))
    if s >= 0.25 and n >= 3 and srcs >= 2:
        return "High", "Strong match across multiple source types."
    if s >= 0.18 and n >= 2:
        return "High", "Strong similarity with multiple evidence chunks."
    if s >= 0.10:
        return "Medium", "Relevant match found — evidence may be limited."
    return "Low", "Weak similarity — answer may be incomplete."

def topic_supported(question, results):
    ql = question.lower()
    combined = " ".join(r["text"].lower() for r in results)
    topics = ["diabetes","hypertension","blood pressure","malaria","asthma",
              "cancer","tuberculosis","dengue","pneumonia","covid","stroke","kidney"]
    mentioned = [t for t in topics if t in ql]
    return not mentioned or any(t in combined for t in mentioned)

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="MedRAG Navigator", page_icon="🏥", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
#MainMenu, footer { visibility: hidden; }
.stApp { background: #0a0f1a !important; }
.main .block-container { padding: 1.5rem 2rem !important; max-width: 100% !important; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0d1117 !important;
    border-right: 1px solid #1e2530 !important;
    min-width: 260px !important;
}
section[data-testid="stSidebar"] .stSelectbox label {
    font-size: 12px !important; font-weight: 700 !important;
    color: #475569 !important; text-transform: uppercase !important; letter-spacing: 1px !important;
}
section[data-testid="stSidebar"] .stSelectbox > div > div {
    background: #161b22 !important; border: 1px solid #1e2530 !important;
    border-radius: 8px !important; color: #94a3b8 !important; font-size: 13px !important;
}
section[data-testid="stSidebar"] .stSlider label {
    font-size: 12px !important; font-weight: 700 !important;
    color: #475569 !important; text-transform: uppercase !important; letter-spacing: 1px !important;
}
section[data-testid="stSidebar"] .stToggle label {
    color: #94a3b8 !important; font-size: 13px !important;
}
section[data-testid="stSidebar"] [role="switch"][aria-checked="true"] {
    background: #0ea5e9 !important;
}

/* Hero card */
.hero-card {
    background: linear-gradient(135deg, #0f1f2e, #0d1b2a, #0a1628);
    border: 1px solid #1a3040; border-radius: 16px;
    padding: 44px 48px; margin-bottom: 24px;
}
.hero-eyebrow {
    font-size: 11px; font-weight: 700; letter-spacing: 2.5px;
    text-transform: uppercase; color: #38bdf8; margin-bottom: 14px;
}
.hero-title {
    font-size: 36px; font-weight: 800; color: #f1f5f9;
    line-height: 1.2; margin-bottom: 14px; letter-spacing: -0.5px;
}
.hero-title .hl { color: #38bdf8; }
.hero-sub { font-size: 14px; color: #64748b; line-height: 1.7; margin-bottom: 24px; }
.hero-chips { display: flex; gap: 10px; flex-wrap: wrap; }
.hero-chip {
    background: rgba(14,165,233,0.08); border: 1px solid rgba(14,165,233,0.2);
    color: #38bdf8; font-size: 12px; font-weight: 600;
    padding: 6px 14px; border-radius: 40px;
}

/* Search input - VISIBLE */
.stTextInput { margin-bottom: 8px !important; }
.stTextInput label { 
    color: #94a3b8 !important; font-size: 13px !important; 
    font-weight: 600 !important; display: block !important;
    margin-bottom: 6px !important;
}
.stTextInput > div > div > input {
    background: #161b22 !important;
    border: 1.5px solid #30363d !important;
    border-radius: 10px !important; color: #f1f5f9 !important;
    font-size: 15px !important; padding: 14px 18px !important;
    font-family: 'Inter', sans-serif !important;
    height: 52px !important;
}
.stTextInput > div > div > input:focus {
    border-color: #0ea5e9 !important;
    box-shadow: 0 0 0 3px rgba(14,165,233,0.15) !important;
    background: #0d1a24 !important; outline: none !important;
}
.stTextInput > div > div > input::placeholder { color: #475569 !important; }

/* Search button */
.stButton > button {
    background: linear-gradient(135deg, #06b6d4, #0ea5e9) !important;
    color: #fff !important; font-weight: 700 !important; font-size: 15px !important;
    border: none !important; border-radius: 10px !important;
    height: 52px !important; width: 100% !important;
    transition: opacity 0.2s !important; cursor: pointer !important;
}
.stButton > button:hover { opacity: 0.88 !important; }

/* Sample label */
.sample-label {
    font-size: 11px; font-weight: 700; color: #334155;
    letter-spacing: 1px; text-transform: uppercase; margin: 20px 0 10px;
}

/* Results */
.ai-block {
    background: rgba(14,165,233,0.04); border: 1px solid rgba(14,165,233,0.15);
    border-left: 4px solid #0ea5e9; border-radius: 12px; padding: 22px 24px; margin-bottom: 20px;
}
.ai-label { font-size: 11px; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase; color: #38bdf8; margin-bottom: 14px; }
.ai-body { font-size: 14px; line-height: 1.85; color: #cbd5e1; white-space: pre-wrap; }
.slabel { font-size: 11px; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase; color: #334155; margin: 22px 0 10px; padding-bottom: 8px; border-bottom: 1px solid #1e2530; }
.pills { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
.pill { background: rgba(34,197,94,0.08); border: 1px solid rgba(34,197,94,0.2); color: #4ade80; border-radius: 40px; padding: 4px 14px; font-size: 12px; font-weight: 600; }
.ev-card { background: #0d1117; border: 1px solid #1e2530; border-radius: 10px; padding: 16px 20px; margin-bottom: 10px; }
.ev-meta { display: flex; align-items: center; gap: 8px; font-size: 11px; color: #475569; font-weight: 600; text-transform: uppercase; margin-bottom: 8px; flex-wrap: wrap; }
.ev-tag { background: #161b22; color: #64748b; padding: 2px 8px; border-radius: 4px; }
.ev-score { background: rgba(34,197,94,0.08); color: #4ade80; padding: 2px 8px; border-radius: 4px; font-weight: 700; margin-left: auto; }
.ev-text { font-size: 13px; color: #64748b; line-height: 1.7; }
.badge-high { background:rgba(34,197,94,0.08); border:1px solid rgba(34,197,94,0.2); color:#4ade80; display:inline-block; padding:4px 14px; border-radius:40px; font-size:12px; font-weight:700; }
.badge-med  { background:rgba(245,158,11,0.08); border:1px solid rgba(245,158,11,0.2); color:#fbbf24; display:inline-block; padding:4px 14px; border-radius:40px; font-size:12px; font-weight:700; }
.badge-low  { background:rgba(239,68,68,0.08); border:1px solid rgba(239,68,68,0.2); color:#f87171; display:inline-block; padding:4px 14px; border-radius:40px; font-size:12px; font-weight:700; }
.conf-reason { font-size:13px; color:#475569; margin-left:10px; }
.cit-table { width:100%; border-collapse:collapse; font-size:12px; }
.cit-table th { text-align:left; color:#475569; font-weight:600; padding:7px 10px; border-bottom:1px solid #1e2530; }
.cit-table td { padding:8px 10px; color:#475569; border-bottom:1px solid #161b22; }
.safety-note { background:rgba(99,102,241,0.07); border:1px solid rgba(99,102,241,0.18); border-radius:10px; padding:14px 18px; font-size:13px; color:#a5b4fc; line-height:1.65; margin-top:24px; }
[data-testid="stExpander"] { background:#0d1117 !important; border:1px solid #1e2530 !important; border-radius:10px !important; }
[data-testid="stExpander"] summary { color:#64748b !important; font-size:13px !important; font-weight:600 !important; }
.stSpinner > div { border-top-color:#0ea5e9 !important; }
</style>
""", unsafe_allow_html=True)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
with st.spinner("Loading documents…"):
    documents   = load_all_documents()
    chunks      = create_chunks(documents)

pdf_count   = len(set(d["file_name"] for d in documents))
page_count  = len(documents)
chunk_count = len(chunks)

# ── SESSION STATE ─────────────────────────────────────────────────────────────
for k, v in [("page","landing"),("question",""),("results",[]),("typed_q",""),("use_groq",True)]:
    if k not in st.session_state:
        st.session_state[k] = v

# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(f"""
    <div style="padding:20px 8px 14px;border-bottom:1px solid #1e2530;margin-bottom:16px;">
        <span style="font-size:22px;">🏥</span>
        <span style="font-size:15px;font-weight:700;color:#f1f5f9;margin-left:8px;">MedRAG Navigator</span>
    </div>
    <div style="padding:6px 8px;font-size:13px;color:#94a3b8;">
        📄 &nbsp;<b style="color:#f1f5f9;">Pages loaded:</b> {page_count}
    </div>
    <div style="padding:6px 8px;font-size:13px;color:#94a3b8;">
        🧩 &nbsp;<b style="color:#f1f5f9;">Chunks indexed:</b> {chunk_count}
    </div>
    <hr style="border-color:#1e2530;margin:14px 0;">
    """, unsafe_allow_html=True)

    selected_source = st.selectbox(
        "Search source",
        ["All sources", "Clinical guidelines", "Research papers", "Treatment protocols"],
        key="src_sel"
    )
    top_k    = st.slider("Evidence results", min_value=1, max_value=10, value=5, step=1)
    use_groq = st.toggle("🤖 Groq AI Answer", value=True)

    st.markdown("""
    <hr style="border-color:#1e2530;margin:14px 0;">
    <div style="font-size:11px;color:#334155;">Model: LLaMA 3.3 · 70B via Groq</div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  LANDING PAGE
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.page == "landing":

    st.markdown(f"""
    <div class="hero-card">
        <div class="hero-eyebrow">Clinical Knowledge Navigator</div>
        <div class="hero-title">
            Evidence-based answers<br>from your <span class="hl">medical documents</span>
        </div>
        <div class="hero-sub">
            Search clinical guidelines, research papers, and treatment protocols —
            with AI-powered synthesis via Groq LLaMA 3.
        </div>
        <div class="hero-chips">
            <span class="hero-chip">📄 {page_count} pages indexed</span>
            <span class="hero-chip">🧩 {chunk_count} chunks</span>
            <span class="hero-chip">🤖 LLaMA 3.3 · 70B</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Search row: input + button side by side ──
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        question_input = st.text_input(
            "Ask a clinical question",
            placeholder="e.g. what are remedies for diabetes?",
            value=st.session_state.typed_q,
            key="main_q"
        )
    with col_btn:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        search_clicked = st.button("🔍 Search", type="primary", use_container_width=True)

    if search_clicked:
        if question_input.strip():
            st.session_state.question = question_input
            st.session_state.use_groq = use_groq
            with st.spinner("Searching documents…"):
                st.session_state.results = search_chunks(
                    question_input, chunks, selected_source, top_k=top_k)
            st.session_state.page = "results"
            st.rerun()
        else:
            st.warning("Please type a question in the box above before searching.")

    # ── Sample questions ──
    st.markdown('<p class="sample-label">Try a sample question</p>', unsafe_allow_html=True)

    SAMPLES = [
        "What medicines are recommended for type 2 diabetes?",
        "What are second-line treatments after metformin?",
        "When should insulin be started in type 2 diabetes?",
        "What are WHO recommendations for diabetes management?",
        "What is the role of SGLT-2 inhibitors in diabetes?",
        "What are contraindications for metformin?",
    ]
    ca, cb = st.columns(2)
    for i, sq in enumerate(SAMPLES):
        with (ca if i % 2 == 0 else cb):
            if st.button(sq, key=f"chip_{i}", use_container_width=True):
                st.session_state.question = sq
                st.session_state.use_groq = use_groq
                with st.spinner("Searching…"):
                    st.session_state.results = search_chunks(
                        sq, chunks, selected_source, top_k=top_k)
                st.session_state.page = "results"
                st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
#  RESULTS PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "results":

    if st.button("← Back to search"):
        st.session_state.page    = "landing"
        st.session_state.typed_q = st.session_state.question
        st.rerun()

    question   = st.session_state.question
    results    = st.session_state.results
    use_groq   = st.session_state.get("use_groq", True)
    confidence, conf_reason = calculate_confidence(results)

    st.markdown(
        f'<h3 style="color:#f1f5f9;margin-bottom:24px;font-size:20px;">'
        f'Results for: {question}</h3>',
        unsafe_allow_html=True
    )

    if not results or not topic_supported(question, results):
        st.info("No matching evidence found. Try a different question or add more PDFs.")
    else:
        # AI Answer
        if use_groq:
            st.markdown('<div class="slabel">AI-generated answer</div>', unsafe_allow_html=True)
            with st.spinner("Synthesising via Groq LLaMA 3.3…"):
                answer = generate_llm_answer(question, results)
            st.markdown(f"""
            <div class="ai-block">
                <div class="ai-label">🤖 Groq LLaMA 3.3 · 70B — Evidence-grounded</div>
                <div class="ai-body">{answer}</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.info("Enable the Groq AI Answer toggle in the sidebar to generate an AI answer.")

        # Treatment terms
        terms = extract_treatment_terms(results)
        if terms:
            st.markdown('<div class="slabel">Treatment terms identified</div>', unsafe_allow_html=True)
            pills = "".join(f'<span class="pill">✓ {t}</span>' for t in terms)
            st.markdown(f'<div class="pills">{pills}</div>', unsafe_allow_html=True)

        # Confidence
        st.markdown('<div class="slabel">Confidence</div>', unsafe_allow_html=True)
        badge_cls = {"High":"badge-high","Medium":"badge-med","Low":"badge-low"}[confidence]
        st.markdown(
            f'<span class="{badge_cls}">{confidence}</span>'
            f'<span class="conf-reason">{conf_reason}</span>',
            unsafe_allow_html=True
        )

        # Best evidence
        st.markdown('<div class="slabel">Best matching evidence</div>', unsafe_allow_html=True)
        b = results[0]
        st.markdown(f"""
        <div class="ev-card">
            <div class="ev-meta">
                <span class="ev-tag">{b['source_type'].replace('_',' ').title()}</span>
                {b['file_name']} · Page {b['page']}
                <span class="ev-score">Score {b['score']:.3f}</span>
            </div>
            <div class="ev-text">{b['text'][:900]}...</div>
        </div>""", unsafe_allow_html=True)

        # All evidence
        with st.expander(f"📚 View all {len(results)} evidence chunks"):
            for i, r in enumerate(results, 1):
                st.markdown(f"""
                <div class="ev-card">
                    <div class="ev-meta">
                        <span class="ev-tag">{r['source_type'].replace('_',' ').title()}</span>
                        Chunk {i} · {r['file_name']} · Page {r['page']}
                        <span class="ev-score">Score {r['score']:.3f}</span>
                    </div>
                    <div class="ev-text">{r['text'][:600]}...</div>
                </div>""", unsafe_allow_html=True)

        # Citations
        with st.expander("🔖 Full citation table"):
            rows = "".join(
                f"<tr><td>[{i}]</td>"
                f"<td>{r['source_type'].replace('_',' ').title()}</td>"
                f"<td>{r['file_name']}</td><td>{r['page']}</td>"
                f"<td>{r['chunk_number']}</td><td>{r['score']:.4f}</td></tr>"
                for i, r in enumerate(results, 1))
            st.markdown(f"""
            <table class="cit-table">
                <thead><tr>
                    <th>#</th><th>Source</th><th>File</th>
                    <th>Page</th><th>Chunk</th><th>Score</th>
                </tr></thead>
                <tbody>{rows}</tbody>
            </table>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="safety-note">
            <strong>⚕️ Clinical safety notice:</strong> This tool retrieves evidence from your
            local documents only. Always verify with current guidelines and consult a clinician.
        </div>""", unsafe_allow_html=True)