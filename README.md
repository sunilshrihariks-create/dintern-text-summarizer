
# Smart Text Summarizer

An ML-powered text summarization application built using Python, Streamlit, Hugging Face Transformers and DistilBART.

## Features
- Summarizes long text automatically.
- Supports TXT file uploads.
- Adjustable summary length.
- Displays original and summary word counts.
- Shows text reduction percentage.

## Technologies
- Python
- Streamlit
- PyTorch
- Hugging Face Transformers
- DistilBART

## Installation

pip install -r requirements.txt

## Run Application

streamlit run app.py

## Model

sshleifer/distilbart-cnn-12-6

The pretrained model is downloaded automatically the first time it is used.

## Note

This application uses a pretrained model. An internet connection is required for the initial model download.
