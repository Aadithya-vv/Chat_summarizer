import re
import streamlit as st
from transformers import pipeline
import torch

# ---------------- GPU Check ----------------
if torch.cuda.is_available():
    DEVICE = 0
    gpu_name = torch.cuda.get_device_name(0)
else:
    DEVICE = -1
    gpu_name = "CPU only"

st.sidebar.info(f"Running on: **{gpu_name}**")


# ---------------- Load Summarizer ----------------
@st.cache_resource
def load_summarizer():
    # Chat-trained summarizer (SAMSum dataset)
    return pipeline(
        "summarization",
        model="philschmid/bart-large-cnn-samsum",
        device=DEVICE
    )

summarizer = load_summarizer()


# ---------------- Chat Preprocessor ----------------
def preprocess_chat(text, max_messages=200):
    """Parse WhatsApp chat exports and split into chunks."""
    lines = text.strip().split("\n")
    messages = []

    # Match both WhatsApp export formats
    patterns = [
        r"^\[(\d{1,2}:\d{2}(?::\d{2})?, \d{1,2}/\d{1,2}/\d{2,4})\] (.*?): (.*)",
        r"^(\d{1,2}/\d{1,2}/\d{2,4}, \d{1,2}:\d{2}(?: [APap][Mm])?) - (.*?): (.*)",
    ]

    for line in lines:
        matched = False
        for pat in patterns:
            match = re.match(pat, line)
            if match:
                sender, msg = match.groups()[-2], match.groups()[-1]
                messages.append(f"{sender}: {msg}")
                matched = True
                break
        if not matched:
            if messages:
                messages[-1] += " " + line.strip()

    # Split into chunks
    chunks, chunk = [], []
    for i, msg in enumerate(messages, 1):
        chunk.append(msg)
        if i % max_messages == 0:
            chunks.append("\n".join(chunk))
            chunk = []
    if chunk:
        chunks.append("\n".join(chunk))

    return chunks


# ---------------- Chat Formatter ----------------
def format_for_summary(messages):
    """Keep chat lines in dialogue style for SAMSum model."""
    formatted = []
    for line in messages.split("\n"):
        if ":" in line:
            sender, msg = line.split(":", 1)
            formatted.append(f"{sender.strip()}: {msg.strip()}")
    return "\n".join(formatted)


# ---------------- Fallback Extractive Summary ----------------
def extractive_summary(text, max_sentences=3):
    """Backup: pick top sentences if AI fails."""
    sentences = [s.strip() for s in text.split("\n") if len(s.split()) > 3]
    return " ".join(sentences[:max_sentences]) if sentences else "(No valid summary)"


# ---------------- Safe Summarizer ----------------
def safe_summarize(text, max_len=120):
    formatted = format_for_summary(text)

    try:
        result = summarizer(
            formatted,
            max_length=max_len,
            min_length=20,
            do_sample=False,
            truncation=True,
        )
        summary = result[0]["summary_text"].strip()

        # Limit to 2–4 sentences
        sentences = summary.split(". ")
        if len(sentences) > 4:
            summary = ". ".join(sentences[:4]) + "."

        return summary
    except Exception:
        return extractive_summary(text)


def summarize_chunks(chunks, max_len=120):
    summaries = []
    for i, chunk in enumerate(chunks, 1):
        try:
            summaries.append(safe_summarize(chunk, max_len))
        except Exception as e:
            summaries.append(f"(Error in chunk {i}: {e})")

    combined = " ".join(summaries)

    if len(summaries) > 1:
        try:
            return safe_summarize(combined, max_len=150)
        except:
            return extractive_summary(combined)
    else:
        return combined


# ---------------- Streamlit UI ----------------
st.title("📱 WhatsApp Chat Summarizer (Chat-Trained Model)")

st.write("Upload a WhatsApp `.txt` file OR paste chat text below.")

uploaded_file = st.file_uploader("Upload WhatsApp chat (.txt)", type=["txt"])
chat_text_input = st.text_area("Or paste chat messages here:")
chunk_size = st.slider("Messages per chunk", min_value=50, max_value=300, value=150, step=25)

if st.button("Summarize Chat"):
    if uploaded_file is not None:
        chat_text = uploaded_file.read().decode("utf-8")
    elif chat_text_input.strip():
        chat_text = chat_text_input.strip()
    else:
        st.warning("⚠️ Please upload a chat file or paste chat text.")
        chat_text = None

    if chat_text:
        with st.spinner("⏳ Summarizing chat..."):
            chunks = preprocess_chat(chat_text, max_messages=chunk_size)
            summary = summarize_chunks(chunks)

        st.success("✅ Chat Summary")
        st.write(summary)
        st.text_area("📋 Copy Summary:", summary, height=200)
        st.info(f"Processed {len(chunks)} chunks with chunk size {chunk_size}.")
