
import streamlit as st
import tempfile
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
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

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


# Load Hugging Face Model
@st.cache_resource
def load_llm():

    return pipeline(
        task="text2text-generation",
        model="google/flan-t5-small",
        device=-1
    )


# Process PDF Document
def process_pdf(uploaded_file):

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:

        temp_file.write(uploaded_file.getvalue())
        file_path = temp_file.name

    try:

        # Load PDF
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        if not any(
            doc.page_content.strip()
            for doc in documents
        ):
            raise ValueError(
                "No readable text found in the PDF."
            )

        # Split Document
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=60
        )

        chunks = splitter.split_documents(documents)

        chunks = [
            chunk for chunk in chunks
            if chunk.page_content.strip()
        ]

        # Generate Embeddings
        embeddings = load_embeddings()

        # Create FAISS Vector Database
        vector_store = FAISS.from_documents(
            chunks,
            embeddings,
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT
        )

        return vector_store, len(chunks)

    finally:

        if os.path.exists(file_path):
            os.remove(file_path)


# Generate Answer
def generate_answer(question, vector_store):

    # Retrieve Relevant Documents
    results = vector_store.similarity_search(
        question,
        k=3
    )

    # Load LLM
    llm = load_llm()

    # Prepare Context
    context = "\n\n".join(
        doc.page_content for doc in results
    )

    # Limit context to model token capacity
    tokenizer = llm.tokenizer

    question_tokens = tokenizer.encode(
        question,
        add_special_tokens=False
    )

    if len(question_tokens) > 100:
        raise ValueError("Please enter a shorter question.")

    instructions = (
        "Answer using only the given context. "
        "If the answer is not present, say "
        "'Information not found in the document.'"
    )

    prompt_template = (
        f"{instructions}\n"
        f"Question: {question}\n"
        "Context: \nAnswer:"
    )

    available_tokens = 512 - len(
        tokenizer.encode(prompt_template)
    ) - 10

    context_tokens = tokenizer.encode(
        context,
        add_special_tokens=False
    )

    context = tokenizer.decode(
        context_tokens[:max(0, available_tokens)],
        skip_special_tokens=True
    )

    # Create Prompt
    prompt = f"""
{instructions}

Question: {question}

Context:
{context}

Answer:
"""

    # Generate Response
    output = llm(
        prompt,
        max_new_tokens=120,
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

if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Sidebar
with st.sidebar:

    st.header("📂 Upload Document")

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

    st.write("• Python")
    st.write("• LangChain")
    st.write("• Hugging Face")
    st.write("• FAISS Vector Database")
    st.write("• RAG")
    st.write("• Streamlit")

    st.divider()

    st.subheader("AI Models")

    st.write("Embedding: MiniLM-L6-v2")
    st.write("Generation: FLAN-T5-Small")

    st.divider()

    if st.button(
        "Clear Chat",
        use_container_width=True
    ):
        st.session_state.chat_history = []

    st.caption("Developed by Maniram Swami")


# Process Uploaded Document
if process_button:

    if uploaded_file is None:

        st.warning("Please upload a PDF document.")

    else:

        st.session_state.vector_store = None
        st.session_state.processed_file = None
        st.session_state.chat_history = []
        st.session_state.total_chunks = 0

        try:

            with st.spinner(
                "Processing your document..."
            ):

                vector_store, total_chunks = process_pdf(
                    uploaded_file
                )

                st.session_state.vector_store = vector_store

                st.session_state.processed_file = (
                    uploaded_file.name
                )

                st.session_state.total_chunks = total_chunks

            st.success(
                "Document processed successfully!"
            )

        except Exception as e:

            st.error(
                f"Error processing document: {e}"
            )


# Question Answering Interface
if st.session_state.vector_store is not None:

    st.success(
        f"Active Document: "
        f"{st.session_state.processed_file}"
    )

    st.info(
        f"Total Text Chunks: "
        f"{st.session_state.total_chunks}"
    )

    # Display Chat History
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.write(message["content"])

            if message.get("sources"):

                with st.expander("View Retrieved Sources"):

                    for i, source in enumerate(
                        message["sources"]
                    ):

                        page = source.metadata.get("page")

                        page_number = (
                            page + 1
                            if isinstance(page, int)
                            else "Unknown"
                        )

                        st.markdown(
                            f"**Source {i + 1} | "
                            f"Page {page_number}**"
                        )

                        st.write(source.page_content)
                        st.divider()

    # User Question
    question = st.chat_input(
        "Ask a question about your document..."
    )

    if question and question.strip():

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner("Generating answer..."):

                    answer, sources = generate_answer(
                        question,
                        st.session_state.vector_store
                    )

                st.write(answer)

                # Display Sources
                with st.expander("View Retrieved Sources"):

                    for i, source in enumerate(sources):

                        page = source.metadata.get("page")

                        page_number = (
                            page + 1
                            if isinstance(page, int)
                            else "Unknown"
                        )

                        st.markdown(
                            f"**Source {i + 1} | "
                            f"Page {page_number}**"
                        )

                        st.write(source.page_content)
                        st.divider()

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                st.error(
                    f"Error generating answer: {e}"
                )

else:

    st.info(
        "Upload and process a PDF document "
        "to start asking questions."
    )


# Footer
st.divider()

st.caption(
    "AI Document Assistant | "
    "Developed by Maniram Swami"
)
