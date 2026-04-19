"""
Example comparing different evaluation metrics.

This example demonstrates how to use additional metrics like ROUGE, BERTScore, etc.
"""

from reflex import LogSummaryEvaluator, HuggingFaceProvider
from reflex.metrics import SimilarityMetrics


def compare_metrics(logs: list, summaries: list):
    """
    Compare different evaluation metrics.
    
    Args:
        logs: List of log texts
        summaries: List of corresponding summaries
    """
    print("=== Computing Additional Metrics ===\n")
    
    # TF-IDF Cosine Similarity
    try:
        tfidf_scores = SimilarityMetrics.tfidf_cosine(logs, summaries)
        print(f"TF-IDF Cosine Scores: {tfidf_scores}")
    except ImportError as e:
        print(f"TF-IDF not available: {e}")
    
    # ROUGE Scores
    try:
        rouge_scores = SimilarityMetrics.rouge_scores(logs, summaries)
        print(f"\nROUGE-1 Scores: {rouge_scores.get('rouge1', [])}")
        print(f"ROUGE-L Scores: {rouge_scores.get('rougeL', [])}")
    except ImportError as e:
        print(f"ROUGE not available: {e}")
    
    # BERTScore
    try:
        bert_scores = SimilarityMetrics.bert_scores(logs, summaries)
        print(f"\nBERTScore F1: {bert_scores}")
    except ImportError as e:
        print(f"BERTScore not available: {e}")
    
    # KL Divergence
    kl_scores = SimilarityMetrics.kl_divergence(logs, summaries)
    print(f"\nKL Divergence: {kl_scores}")


if __name__ == "__main__":
    # Example data
    logs = [
        "INFO dfs.DataNode$DataXceiver : Receiving block blk_5601669058330320847",
        "INFO dfs.FSNamesystem : BLOCK* NameSystem.addStoredBlock : blockMap updated"
    ]
    summaries = [
        "Receiving block src; blockMap updated",
        "Verification succeeded; blockMap updated"
    ]
    
    compare_metrics(logs, summaries)

