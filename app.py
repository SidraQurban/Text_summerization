import streamlit as st
from model import Summarizer
from utils import clean_text, chunk_text
from evaluation import compute_rouge_scores
import logging

# Page Setup
st.set_page_config(page_title="AI Text Summarizer", page_icon="📝", layout="wide")

# Static styles
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
    }
    .stTextArea textarea {
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_summarizer():
    return Summarizer()

def main():
    st.title("📝 AI Text Summarizer")
    st.markdown("---")

    # Load model
    summarizer = load_summarizer()

    # Sidebar Sidebar
    st.sidebar.title("Configuration")
    max_len = st.sidebar.slider("Max Length", 50, 500, 150)
    min_len = st.sidebar.slider("Min Length", 20, 200, 50)
    num_beams = st.sidebar.slider("Beam Search Size", 1, 8, 4)
    do_sample = st.sidebar.checkbox("Use Sampling", value=False)
    
    # Input Section
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Input Text")
        input_text = st.text_area("Enter long text to summarize...", height=400)
        
        if input_text:
            word_count = len(input_text.split())
            st.info(f"Input Word Count: {word_count}")

    with col2:
        st.subheader("Generated Summary")
        if st.button("Summarize 🚀"):
            if not input_text.strip():
                st.error("Please provide some text to summarize.")
            else:
                with st.status("Cleaning and chunking text..."):
                    cleaned = clean_text(input_text)
                    chunks = chunk_text(cleaned, summarizer.tokenizer)
                
                with st.spinner(f"Generating summary for {len(chunks)} chunks..."):
                    try:
                        final_summary = summarizer.summarize(
                            chunks, 
                            max_length=max_len, 
                            min_length=min_len, 
                            num_beams=num_beams,
                            do_sample=do_sample
                        )
                        st.session_state['summary'] = final_summary
                    except Exception as e:
                        st.error(f"Error during summarization: {e}")

        if 'summary' in st.session_state:
            st.success("Summary Generated!")
            st.write(st.session_state['summary'])
            
            summary_word_count = len(st.session_state['summary'].split())
            st.info(f"Summary Word Count: {summary_word_count}")
            
            # Download button
            st.download_button(
                label="Download Summary",
                data=st.session_state['summary'],
                file_name="summary.txt",
                mime="text/plain"
            )

    # Evaluation Section
    st.markdown("---")
    st.subheader("Evaluation (ROUGE Score)")
    ref_text = st.text_area("Enter reference summary (optional for metrics):", height=100)
    
    if st.button("Calculate Metrics 📊"):
        if 'summary' not in st.session_state:
            st.warning("Please generate a summary first.")
        elif not ref_text.strip():
            st.warning("Please provide a reference summary for comparison.")
        else:
            metrics_df = compute_rouge_scores(st.session_state['summary'], ref_text)
            st.table(metrics_df)

if __name__ == "__main__":
    main()
