import argparse
from model import Summarizer
from utils import clean_text, chunk_text
import sys

def main():
    parser = argparse.ArgumentParser(description="CLI tool for AI Text Summarization")
    parser.add_argument("--file", type=str, help="Path to text file to summarize")
    parser.add_argument("--max_len", type=int, default=150, help="Max summary length per chunk")
    parser.add_argument("--min_len", type=int, default=50, help="Min summary length per chunk")
    
    args = parser.parse_args()
    
    if args.file:
        try:
            with open(args.file, 'r', encoding='utf-8') as f:
                text = f.read()
        except Exception as e:
            print(f"Error reading file: {e}")
            sys.exit(1)
    else:
        print("Reading from stdin... (Press Ctrl+D to finish on Unix or Ctrl+Z on Windows)")
        text = sys.stdin.read()
        
    if not text.strip():
        print("Input text is empty.")
        sys.exit(1)
        
    print("Loading model...")
    summarizer = Summarizer()
    
    print("Cleaning and chunking...")
    cleaned = clean_text(text)
    chunks = chunk_text(cleaned, summarizer.tokenizer)
    
    print(f"Summarizing {len(chunks)} chunks...")
    final_summary = summarizer.summarize(chunks, max_length=args.max_len, min_length=args.min_len)
    
    print("\n--- Summary ---")
    print(final_summary)

if __name__ == "__main__":
    main()
