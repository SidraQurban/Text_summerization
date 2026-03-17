# AI Text Summarizer 📝

A production-quality text summarization system built with Python, Hugging Face Transformers, and Streamlit. This project uses the `facebook/bart-large-cnn` model to generate abstractive summaries of long documents.

## Project Structure

- `app.py`: Streamlit-based web interface.
- `model.py`: Core logic for loading BART and performing summarization.
- `utils.py`: Text preprocessing and Document-to-Chunk logic.
- `evaluation.py`: ROUGE metric calculation helper.
- `cli.py`: Command-line interface for batch processing.
- `requirements.txt`: Python dependencies.

## Key Features

- **Chunking Support**: Handles extremely long documents by splitting them into manageable chunks of 512 tokens.
- **Configurable Parameters**: Control `max_length`, `min_length`, and `num_beams` via the UI.
- **Evaluation**: Compare generated summaries against reference text using ROUGE scores.
- **Interactive UI**: Upload text, view stats, and download results easily.

## Installation

1. **Clone the repository** (if applicable) or navigate to the project folder.
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: On Windows, make sure you have the latest PyTorch installed. Use `pip install torch` if not already present.*

## Usage

### Run Web Application
```bash
streamlit run app.py
```

### Run CLI Tool
```bash
python cli.py --file your_document.txt
```
*Or via stdin*:
```bash
echo "Some long text here..." | python cli.py
```

## How it Works

1. **Preprocessing**: The input text is cleaned and split into tokens.
2. **Chunking**: To avoid BART's 1024-token limit, we split long text into 512-token chunks.
3. **Inference**: Each chunk is summarized independently using BART.
4. **Post-processing**: The individual summaries are merged into a cohesive final output.
5. **Evaluation**: Users can optionally provide a reference summary to calculate precision/recall/F1 via ROUGE.
