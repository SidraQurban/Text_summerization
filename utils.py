import re

def clean_text(text: str) -> str:
    """
    Cleans the input text by removing extra whitespaces and non-printable characters.
    """
    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text)
    # Strip leading/trailing whitespaces
    text = text.strip()
    return text

def chunk_text(text: str, tokenizer, max_tokens: int = 512):
    """
    Splits the text into chunks that fit within the model's token limit.
    Uses the tokenizer to ensure chunks are accurately sized.
    """
    # Tokenize the entire text without truncation
    tokens = tokenizer.encode(text, add_special_tokens=False)
    
    chunks = []
    for i in range(0, len(tokens), max_tokens):
        chunk_tokens = tokens[i:i + max_tokens]
        # Decode tokens back to text
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
        chunks.append(chunk_text)
        
    return chunks
