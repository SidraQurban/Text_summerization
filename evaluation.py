from rouge_score import rouge_scorer
import pandas as pd

def compute_rouge_scores(generated_summary: str, reference_summary: str):
    """
    Computes ROUGE-1, ROUGE-2, and ROUGE-L scores between generated and reference summaries.
    """
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference_summary, generated_summary)
    
    # Format the scores for display
    results = {
        "Metric": ["ROUGE-1", "ROUGE-2", "ROUGE-L"],
        "Precision": [scores['rouge1'].precision, scores['rouge2'].precision, scores['rougeL'].precision],
        "Recall": [scores['rouge1'].recall, scores['rouge2'].recall, scores['rougeL'].recall],
        "F1-Score": [scores['rouge1'].fmeasure, scores['rouge2'].fmeasure, scores['rougeL'].fmeasure]
    }
    
    return pd.DataFrame(results)

if __name__ == "__main__":
    # Example usage/test
    gen = "The cat sat on the mat."
    ref = "A cat is sitting on a mat."
    print(compute_rouge_scores(gen, ref))
