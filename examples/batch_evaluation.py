"""
Batch evaluation example for REFLEX.

This example shows how to evaluate multiple log-summary pairs from a file.
"""

import csv
import os
from reflex import LogSummaryEvaluator, HuggingFaceProvider
from reflex.utils import parse_log_summary_pairs, truncate_message


def batch_evaluate(
    input_file: str,
    output_file: str,
    model_name: str = "facebook/bart-large-cnn",
    max_log_length: int = 1000
):
    """
    Evaluate log summaries in batch from a file.
    
    Args:
        input_file: Path to input file with log-summary pairs
        output_file: Path to output CSV file
        model_name: Hugging Face model name to use
        max_log_length: Maximum log length to process
    """
    # Initialize provider and evaluator
    llm_provider = HuggingFaceProvider(model_name=model_name)
    evaluator = LogSummaryEvaluator(llm_provider)
    
    # Parse input file
    pairs = parse_log_summary_pairs(input_file)
    print(f"Found {len(pairs)} log-summary pairs")
    
    # Open CSV and write header
    with open(output_file, mode='w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ["log_entry_index", "llm_summary", "user_summary", "similarity_score"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for idx, (log, user_summary) in enumerate(pairs, start=1):
            print(f"\n=== Evaluating Log Entry #{idx} ===")
            
            # Truncate log if too long
            log = truncate_message(log, max_log_length)
            
            try:
                result = evaluator.evaluate(log, user_summary)
                print(f"Similarity Score: {result['similarity_score']}")
                
                writer.writerow({
                    "log_entry_index": idx,
                    "llm_summary": result["llm_summary"],
                    "user_summary": result["user_summary"],
                    "similarity_score": result["similarity_score"]
                })
            except Exception as e:
                print(f"Error evaluating entry {idx}: {e}")
                writer.writerow({
                    "log_entry_index": idx,
                    "llm_summary": "<error>",
                    "user_summary": user_summary,
                    "similarity_score": 0.0
                })
    
    print(f"\n Results saved to {output_file}")


if __name__ == "__main__":
    # Example usage - update paths as needed
    input_file = "data/sample_logs.txt"  # Update with your file path
    output_file = "results/evaluation_results.csv"
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    batch_evaluate(input_file, output_file)

