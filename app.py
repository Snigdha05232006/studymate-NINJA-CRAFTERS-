import streamlit as st
import os
from src.pdf_processor import extract_text_from_pdf, chunk_text
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.llm_engine import LLMEngine

st.set_page_config(
    page_title="StudyMate – AI Academic Assistant",
    layout="wide",
    page_icon="📘"
)

st.title("📘 StudyMate – AI-Powered Academic Assistant")
st.caption("Interact with your textbooks, lecture notes and PDFs using conversational AI")

st.sidebar.header("📁 Upload Academic PDFs")
uploaded_files = st.sidebar.file_uploader(
    "Upload multiple PDFs", type=["pdf"], accept_multiple_files=True
)

# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("vector_index", exist_ok=True)

embedder = Embedder()
llm = LLMEngine()
vector_store = VectorStore(dim=384)

# PDF UPLOAD + PROCESSING
if uploaded_files:
    for file in uploaded_files:
        save_path = f"data/{file.name}"
        with open(save_path, "wb") as f:
            f.write(file.read())

        st.sidebar.success(f"Uploaded: {file.name}")

        # Extract and chunk PDF text
        text = extract_text_from_pdf(save_path)
        chunks = chunk_text(text)

        # Embed chunks
        embeddings = embedder.embed(chunks)

        # Add to FAISS
        vector_store.add_embeddings(embeddings, chunks)

    st.success("PDFs processed and indexed successfully!")

# User Question
st.subheader("❓ Ask a Question About Your PDFs")
query = st.text_input("Enter your question")

if st.button("Get Answer") and query:
    query_emb = embedder.embed([query])[0]
    retrieved_chunks = vector_store.search(query_emb, top_k=5)

    combined_context = "\n\n".join(retrieved_chunks)

    with st.spinner("Thinking..."):
        answer = llm.ask(query, combined_context)

    st.write("### 📌 Answer")
    st.write(answer)

    with st.expander("📚 Retrieved Source Chunks"):
        for c in retrieved_chunks:
            st.markdown(f"🔹 {c}")
