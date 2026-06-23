from pathlib import Path

import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_FOLDERS = {
    "clinical_guidelines": Path("data/clinical_guidelines"),
    "research_papers": Path("data/research_papers"),
    "treatment_protocols": Path("data/treatment_protocols"),
}


def read_pdfs_from_folder(source_type, folder_path):
    documents = []

    for pdf_path in folder_path.glob("*.pdf"):
        reader = PdfReader(str(pdf_path))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text()

            if text:
                documents.append({
                    "source_type": source_type,
                    "file_name": pdf_path.name,
                    "page": page_number,
                    "text": text,
                })

    return documents


@st.cache_data
def load_all_documents():
    all_documents = []

    for source_type, folder_path in DATA_FOLDERS.items():
        folder_documents = read_pdfs_from_folder(source_type, folder_path)
        all_documents.extend(folder_documents)

    return all_documents


def is_useful_text(text):
    words = text.split()

    if len(words) < 40:
        return False

    letters = sum(character.isalpha() for character in text)
    total = len(text)

    if total == 0:
        return False

    letter_ratio = letters / total

    if letter_ratio < 0.45:
        return False

    return True


def split_text_into_chunks(text, chunk_size=900, overlap=150):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if is_useful_text(chunk):
            chunks.append(chunk)

        start = end - overlap

    return chunks


def clean_text(text):
    return " ".join(text.split())


def expand_question(question):
    expanded_question = question

    diabetes_terms = [
        "type 2 diabetes",
        "diabetes medicines",
        "antidiabetic therapies",
        "glucose lowering medicines",
        "glycaemic management",
        "initial management",
        "subsequent management",
        "treatment options",
        "metformin",
        "SGLT-2 inhibitor",
        "SGLT2 inhibitor",
        "GLP-1 receptor agonist",
        "DPP-4 inhibitor",
        "sulfonylurea",
        "pioglitazone",
        "insulin",
        "tirzepatide",
    ]

    hypertension_terms = [
        "hypertension",
        "blood pressure",
        "antihypertensive medications",
        "ACE inhibitors",
        "angiotensin converting enzyme inhibitors",
        "angiotensin receptor blockers",
        "ARBs",
        "calcium channel blockers",
        "CCB",
        "thiazide",
        "thiazide-like diuretics",
    ]

    question_lower = question.lower()

    if "diabetes" in question_lower or "type 2" in question_lower:
        expanded_question = question + " " + " ".join(diabetes_terms)

    if "hypertension" in question_lower or "blood pressure" in question_lower:
        expanded_question = question + " " + " ".join(hypertension_terms)

    return expanded_question


@st.cache_data
def create_chunks(documents):
    all_chunks = []

    for document in documents:
        text_chunks = split_text_into_chunks(document["text"])

        for chunk_number, chunk_text in enumerate(text_chunks, start=1):
            all_chunks.append({
                "source_type": document["source_type"],
                "file_name": document["file_name"],
                "page": document["page"],
                "chunk_number": chunk_number,
                "text": clean_text(chunk_text),
            })

    return all_chunks


def filter_chunks_by_source(chunks, selected_source):
    if selected_source == "All sources":
        return chunks

    source_map = {
        "Clinical guidelines": "clinical_guidelines",
        "Research papers": "research_papers",
        "Treatment protocols": "treatment_protocols",
    }

    selected_source_type = source_map[selected_source]

    return [
        chunk for chunk in chunks
        if chunk["source_type"] == selected_source_type
    ]


def is_diabetes_medicine_question(question):
    question_lower = question.lower()

    diabetes_words = [
        "diabetes",
        "type 2",
        "glycaemic",
        "glycemic",
        "glucose",
    ]

    medicine_words = [
        "medicine",
        "medicines",
        "medication",
        "medications",
        "drug",
        "drugs",
        "treatment",
        "therapy",
        "therapies",
        "recommended",
    ]

    has_diabetes_word = any(word in question_lower for word in diabetes_words)
    has_medicine_word = any(word in question_lower for word in medicine_words)

    return has_diabetes_word and has_medicine_word


def chunk_matches_diabetes_medicine(chunk_text):
    text_lower = chunk_text.lower()

    diabetes_terms = [
        "diabetes",
        "type 2 diabetes",
        "glycaemic",
        "glycemic",
        "glucose",
        "hba1c",
    ]

    medicine_terms = [
        "metformin",
        "sglt",
        "sglt-2",
        "sglt2",
        "glp-1",
        "dpp-4",
        "sulfonylurea",
        "sulphonylurea",
        "pioglitazone",
        "insulin",
        "tirzepatide",
        "glucose-lowering",
        "glucose lowering",
        "antidiabetic",
        "medicine",
        "medicines",
        "treatment",
        "therapy",
        "therapies",
    ]

    has_diabetes_term = any(term in text_lower for term in diabetes_terms)
    has_medicine_term = any(term in text_lower for term in medicine_terms)

    return has_diabetes_term and has_medicine_term


def is_hypertension_treatment_question(question):
    question_lower = question.lower()

    hypertension_words = [
        "hypertension",
        "blood pressure",
        "sbp",
        "dbp",
    ]

    treatment_words = [
        "treatment",
        "medicine",
        "medicines",
        "medication",
        "medications",
        "drug",
        "drugs",
        "therapy",
        "recommended",
    ]

    has_hypertension_word = any(word in question_lower for word in hypertension_words)
    has_treatment_word = any(word in question_lower for word in treatment_words)

    return has_hypertension_word and has_treatment_word


def chunk_matches_hypertension_treatment(chunk_text):
    text_lower = chunk_text.lower()

    hypertension_terms = [
        "hypertension",
        "blood pressure",
        "sbp",
        "dbp",
        "antihypertensive",
    ]

    treatment_terms = [
        "ace inhibitor",
        "angiotensin converting enzyme",
        "angiotensin receptor blocker",
        "arb",
        "calcium channel blocker",
        "ccb",
        "thiazide",
        "diuretic",
        "antihypertensive medication",
        "treatment of hypertension",
    ]

    has_hypertension_term = any(term in text_lower for term in hypertension_terms)
    has_treatment_term = any(term in text_lower for term in treatment_terms)

    return has_hypertension_term and has_treatment_term


def search_chunks(question, chunks, selected_source, top_k=5):
    source_filtered_chunks = filter_chunks_by_source(chunks, selected_source)

    if is_diabetes_medicine_question(question):
        filtered_chunks = [
            chunk for chunk in source_filtered_chunks
            if chunk_matches_diabetes_medicine(chunk["text"])
        ]
    elif is_hypertension_treatment_question(question):
        filtered_chunks = [
            chunk for chunk in source_filtered_chunks
            if chunk_matches_hypertension_treatment(chunk["text"])
        ]
    else:
        filtered_chunks = []

    if filtered_chunks:
        chunks_to_search = filtered_chunks
    else:
        chunks_to_search = source_filtered_chunks

    if not chunks_to_search:
        return []

    chunk_texts = [chunk["text"] for chunk in chunks_to_search]

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    chunk_vectors = vectorizer.fit_transform(chunk_texts)

    expanded_question = expand_question(question)
    question_vector = vectorizer.transform([expanded_question])

    similarities = cosine_similarity(question_vector, chunk_vectors).flatten()
    top_indexes = similarities.argsort()[-top_k:][::-1]

    results = []

    for index in top_indexes:
        chunk = chunks_to_search[index]

        if similarities[index] >= 0.12:
            results.append({
                "score": similarities[index],
                "source_type": chunk["source_type"],
                "file_name": chunk["file_name"],
                "page": chunk["page"],
                "chunk_number": chunk["chunk_number"],
                "text": chunk["text"],
            })

    return results


def extract_treatment_terms(results):
    combined_text = " ".join(result["text"].lower() for result in results)

    treatment_terms = {
        "ACE inhibitors": ["ace inhibitor", "angiotensin converting enzyme"],
        "ARBs": ["arb", "angiotensin receptor blocker"],
        "calcium channel blockers": ["calcium channel blocker", "ccb"],
        "thiazide or thiazide-like diuretics": ["thiazide", "thiazide-like diuretic"],
        "metformin": ["metformin"],
        "SGLT-2 inhibitors": ["sglt-2", "sglt2"],
        "GLP-1 receptor agonists": ["glp-1 receptor agonist", "glp-1"],
        "DPP-4 inhibitors": ["dpp-4 inhibitor", "dpp-4"],
        "sulfonylureas": ["sulfonylurea", "sulphonylurea"],
        "pioglitazone": ["pioglitazone"],
        "insulin-based treatment": ["insulin-based", "insulin"],
        "tirzepatide": ["tirzepatide"],
    }

    found_terms = []

    for display_name, search_terms in treatment_terms.items():
        for search_term in search_terms:
            if search_term in combined_text:
                found_terms.append(display_name)
                break

    return found_terms

def topic_supported_by_results(question, results):
    question_lower = question.lower()
    combined_text = " ".join(result["text"].lower() for result in results)

    known_topics = [
        "diabetes",
        "hypertension",
        "blood pressure",
        "malaria",
        "asthma",
        "cancer",
        "tuberculosis",
        "tb",
        "dengue",
        "pneumonia",
        "covid",
        "stroke",
        "kidney disease",
        "heart failure",
    ]

    mentioned_topics = [
        topic for topic in known_topics
        if topic in question_lower
    ]

    if not mentioned_topics:
        return True

    for topic in mentioned_topics:
        if topic in combined_text:
            return True

    return False

def calculate_confidence(results):
    if not results:
        return "Low", "No matching evidence was found in the selected local documents."

    best_score = results[0]["score"]
    result_count = len(results)
    source_types = set(result["source_type"] for result in results)

    if best_score >= 0.25 and result_count >= 3 and len(source_types) >= 2:
        confidence = "High"
        reason = (
            "The top match had a strong similarity score, several evidence chunks were found, "
            "and evidence came from more than one source type."
        )
    elif best_score >= 0.20 and result_count >= 2:
        confidence = "High"
        reason = (
            "The top match had a strong similarity score and multiple evidence chunks were found."
        )
    elif best_score >= 0.12:
        confidence = "Medium"
        reason = (
            "The top match was relevant, but evidence may be limited or from only one source type."
        )
    else:
        confidence = "Low"
        reason = (
            "The retrieved chunks had weak similarity scores, so the answer may be incomplete."
        )

    return confidence, reason


def display_answer(question, results):
    confidence, confidence_reason = calculate_confidence(results)
    if results and not topic_supported_by_results(question, results):
        st.subheader("Direct Answer")
        st.write(
            "I could not find this topic in the selected local clinical guidelines, "
            "research papers, or treatment protocols."
        )
        st.subheader("Confidence")
        st.error("Low")
        st.write("The retrieved text did not support the main topic asked in the question.")
        return

    if not results:
        st.subheader("Direct Answer")
        st.write(
            "I could not find this information in the selected local clinical guidelines, "
            "research papers, or treatment protocols."
        )
        st.subheader("Confidence")
        st.error("Low")
        st.write("No matching evidence was found in the selected source.")
        return

    st.subheader("Direct Answer")

    treatment_terms = extract_treatment_terms(results)

    if treatment_terms:
        st.write("Treatment terms found in the retrieved evidence:")
        for term in treatment_terms:
            st.markdown(f"- {term}")
    else:
        st.write(
            "Based on the most relevant local document excerpts, the following evidence may answer the question."
        )

    st.subheader("Best Match")
    best_result = results[0]
    st.write(best_result["text"][:1000] + "...")
    st.caption(
        f"From {best_result['file_name']}, page {best_result['page']} "
        f"(score: {best_result['score']:.4f})"
    )

    st.subheader("Evidence Summary")

    for number, result in enumerate(results[:3], start=1):
        st.markdown(f"**Evidence {number}**")
        st.write(result["text"][:900] + "...")

    st.subheader("Citations")

    for number, result in enumerate(results, start=1):
        st.write(
            f"{number}. Source type: {result['source_type']} | "
            f"File: {result['file_name']} | "
            f"Page: {result['page']} | "
            f"Chunk: {result['chunk_number']} | "
            f"Score: {result['score']:.4f}"
        )

    st.subheader("Confidence")

    if confidence == "High":
        st.success(confidence)
    elif confidence == "Medium":
        st.warning(confidence)
    else:
        st.error(confidence)

    st.write(confidence_reason)

    st.subheader("Safety Note")
    st.info(
        "This tool retrieves evidence from local documents only. "
        "Verify recommendations against current local policy and clinician judgment."
    )


st.set_page_config(
    page_title="Healthcare Knowledge Navigator",
    page_icon="local",
    layout="wide",
)

st.title("Healthcare Knowledge Navigator")
st.write("Search clinical guidelines, research papers, and treatment protocols from local PDFs only.")

with st.spinner("Loading local PDF documents..."):
    documents = load_all_documents()
    chunks = create_chunks(documents)

st.sidebar.header("Local Knowledge Base")
st.sidebar.write(f"Pages loaded: {len(documents)}")
st.sidebar.write(f"Useful chunks: {len(chunks)}")

st.sidebar.subheader("Document folders")
st.sidebar.write("data/clinical_guidelines")
st.sidebar.write("data/research_papers")
st.sidebar.write("data/treatment_protocols")

selected_source = st.sidebar.selectbox(
    "Search source",
    [
        "All sources",
        "Clinical guidelines",
        "Research papers",
        "Treatment protocols",
    ],
)

top_k = st.sidebar.slider(
    "Number of evidence results",
    min_value=3,
    max_value=10,
    value=5,
)

question = st.text_input("Ask a medical question:")

if st.button("Search Local Documents"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        st.subheader("Selected Source")
        st.write(selected_source)

        st.subheader("Expanded Search Question")
        st.write(expand_question(question))

        results = search_chunks(question, chunks, selected_source, top_k=top_k)

        st.divider()
        display_answer(question, results)