
import streamlit as st
import tempfile
import os
import torch

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline


# Page Configuration
st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📄",
    layout="centered"
)

st.title("📄 AI Document Assistant")
st.caption("Powered by LangChain and Hugging Face")


# Load Embedding Model
@st.cache_resource
def load_embeddings():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return embeddings


# Load Hugging Face LLM
@st.cache_resource
def load_llm():

    model = pipeline(
        task="text2text-generation",
        model="google/flan-t5-base",
        device=0 if torch.cuda.is_available() else -1
    )

    return model


# Process PDF Document
def process_pdf(uploaded_file):

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:

        temp_file.write(uploaded_file.getvalue())
        file_path = temp_file.name

    try:

        # Step 1: Load PDF
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        if not any(doc.page_content.strip() for doc in documents):
            raise ValueError("No readable text found in the PDF.")

        # Step 2: Split Document
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=80
        )

        chunks = splitter.split_documents(documents)

        # Step 3: Generate Embeddings
        embeddings = load_embeddings()

        # Step 4: Create Vector Database
        vector_store = FAISS.from_documents(
            chunks,
            embeddings
        )

        return vector_store, len(chunks)

    finally:
        os.remove(file_path)


# Generate Answer
def generate_answer(question, vector_store):

    # Step 5: Retrieve Relevant Documents
    results = vector_store.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        doc.page_content for doc in results
    )

    # Step 6: Create Prompt
    prompt = f"""
Answer the question using only the context below.
If the answer is not available in the context,
say that the information was not found.

Context:
{context}

Question:
{question}

Answer:
"""

    # Step 7: Generate Answer
    llm = load_llm()

    output = llm(
        prompt,
        max_new_tokens=150,
        do_sample=False,
        truncation=True
    )

    answer = output[0]["generated_text"]

    return answer, results


# Session State
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "processed_file" not in st.session_state:
    st.session_state.processed_file = None


# Sidebar
with st.sidebar:

    st.header("Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    process_button = st.button(
        "Process Document",
        use_container_width=True
    )

    st.divider()

    st.subheader("Technologies Used")

    st.write("• LangChain")
    st.write("• Hugging Face")
    st.write("• FAISS Vector Database")
    st.write("• Streamlit")

    st.divider()

    st.caption("Developed by Maniram Swami")


# Process Uploaded PDF
if process_button:

    if uploaded_file is None:

        st.warning("Please upload a PDF document.")

    else:

        st.session_state.vector_store = None
        st.session_state.processed_file = None

        try:

            with st.spinner("Processing your document..."):

                vector_store, total_chunks = process_pdf(
                    uploaded_file
                )

                st.session_state.vector_store = vector_store
                st.session_state.processed_file = (
                    uploaded_file.name
                )

            st.success("Document processed successfully!")

            st.info(f"Total text chunks: {total_chunks}")

        except Exception as e:

            st.error(f"Error processing document: {e}")


# Question Answering Interface
if st.session_state.vector_store is not None:

    st.success(
        f"Active document: {st.session_state.processed_file}"
    )

    question = st.text_input(
        "Ask a question about your document"
    )

    if st.button("Generate Answer", type="primary"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner("Generating answer..."):

                    answer, sources = generate_answer(
                        question,
                        st.session_state.vector_store
                    )

                st.subheader("AI Generated Answer")

                st.write(answer)

                # Display Source Documents
                with st.expander("View Retrieved Sources"):

                    for i, source in enumerate(sources):

                        page = source.metadata.get("page")

                        page_number = (
                            page + 1 if isinstance(page, int)
                            else "Unknown"
                        )

                        st.markdown(
                            f"**Source {i + 1} | "
                            f"Page {page_number}**"
                        )

                        st.write(source.page_content)

                        st.divider()

            except Exception as e:

                st.error(f"Error generating answer: {e}")

else:

    st.info(
        "Upload and process a PDF to start asking questions."
    )
