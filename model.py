import torch
from transformers import BartForConditionalGeneration, BartTokenizer
from typing import List
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Summarizer:
    def __init__(self, model_name: str = "facebook/bart-large-cnn"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        
        logger.info(f"Loading model: {model_name}")
        self.tokenizer = BartTokenizer.from_pretrained(model_name)
        self.model = BartForConditionalGeneration.from_pretrained(model_name).to(self.device)
        
    def summarize_chunk(self, text: str, max_length: int = 150, min_length: int = 50, num_beams: int = 4, do_sample: bool = False) -> str:
        """
        Summarizes a single chunk of text.
        """
        inputs = self.tokenizer([text], max_length=1024, return_tensors="pt", truncation=True).to(self.device)
        
        # Generate Summary
        summary_ids = self.model.generate(
            inputs["input_ids"],
            num_beams=num_beams,
            max_length=max_length,
            min_length=min_length,
            early_stopping=True,
            do_sample=do_sample
        )
        
        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    def summarize(self, chunks: List[str], **kwargs) -> str:
        """
        Summarizes multiple chunks and joins them.
        """
        summaries = []
        for i, chunk in enumerate(chunks):
            logger.info(f"Summarizing chunk {i+1}/{len(chunks)}...")
            summary = self.summarize_chunk(chunk, **kwargs)
            summaries.append(summary)
            
        return " ".join(summaries)
