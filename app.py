
import streamlit as st
from summarizer import summarize_text
from pypdf import PdfReader
from docx import Document
from io import BytesIO

st.set_page_config(
    page_title="Smart Text Summarizer",
    page_icon="📝",
    layout="wide"
)

st.title("📝 Smart Text Summarizer")
st.write("Generate meaningful summaries from long text using Machine Learning.")

st.info("Powered by Hugging Face Transformers and DistilBART.")

def extract_text(uploaded_file):
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8-sig")

    elif file_name.endswith(".pdf"):
        pdf = PdfReader(BytesIO(uploaded_file.getvalue()))
        return "\n".join(
            page.extract_text() or ""
            for page in pdf.pages
        )

    elif file_name.endswith(".docx"):
        document = Document(BytesIO(uploaded_file.getvalue()))
        return "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

    return ""

text = st.text_area(
    "Enter your text below",
    height=300,
    placeholder="Paste your article, document or paragraph here..."
)

uploaded_file = st.file_uploader(
    "Or upload a document (TXT, PDF, DOCX)",
    type=["txt", "pdf", "docx"]
)

if uploaded_file is not None:
    try:
        extracted_text = extract_text(uploaded_file)

        if extracted_text.strip():
            text = extracted_text
            st.success(f"Successfully extracted text from {uploaded_file.name}")
            st.caption(f"Extracted {len(text.split())} words.")
        else:
            st.warning("No readable text found in this file.")

    except Exception as error:
        st.error(f"Unable to read the uploaded file: {error}")

st.subheader("Summary Settings")

col1, col2 = st.columns(2)

with col1:
    max_length = st.slider(
        "Maximum summary length",
        min_value=50,
        max_value=200,
        value=130
    )

with col2:
    min_length = st.slider(
        "Minimum summary length",
        min_value=10,
        max_value=50,
        value=30
    )

if st.button("Generate Summary", type="primary"):
    if not text.strip():
        st.warning("Please enter text or upload a document.")

    elif min_length >= max_length:
        st.error("Minimum length must be less than maximum length.")

    else:
        try:
            with st.spinner("Loading model and generating summary..."):
                summary = summarize_text(
                    text,
                    max_length=max_length,
                    min_length=min_length
                )

            st.success("Summary generated successfully!")

            st.subheader("Generated Summary")
            st.write(summary)

            original_words = len(text.split())
            summary_words = len(summary.split())

            col1, col2, col3 = st.columns(3)

            col1.metric("Original Word Count", original_words)
            col2.metric("Summary Word Count", summary_words)

            reduction = (
                (original_words - summary_words) /
                original_words
            ) * 100 if original_words else 0

            col3.metric("Text Reduction", f"{reduction:.1f}%")

        except Exception as error:
            st.error(f"Unable to generate summary: {error}")
