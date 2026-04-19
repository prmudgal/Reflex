"""
Script to add additional metrics (BLEU, ROUGE) to existing evaluation CSV files.

This script reads an evaluation CSV and adds BLEU and ROUGE scores.
"""

import csv
import sys
from pathlib import Path

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from rouge_score import rouge_scorer
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("Warning: nltk and rouge-score required for this script")
    print("Install with: pip install nltk rouge-score")


def add_metrics_to_csv(input_file: str, output_file: str):
    """
    Add BLEU and ROUGE metrics to an evaluation CSV file.
    
    Args:
        input_file: Path to input CSV file
        output_file: Path to output CSV file
    """
    if not NLTK_AVAILABLE:
        print("Required packages not installed. Exiting.")
        return
    
    smoother = SmoothingFunction()
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    score_fields = ['similarity_score', 'bleu', 'rouge1', 'rouge2', 'rougeL']
    totals = {field: 0.0 for field in score_fields}
    count = 0
    
    with open(input_file, newline='', encoding='utf-8') as infile, \
         open(output_file, 'w', newline='', encoding='utf-8') as outfile:
        
        reader = csv.DictReader(infile)
        fieldnames = list(reader.fieldnames) + ['bleu', 'rouge1', 'rouge2', 'rougeL']
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for row in reader:
            count += 1
            llm_summary = row['llm_summary'].strip()
            user_summary = row['user_summary'].strip()
            
            # Compute BLEU score
            bleu_ref = [user_summary.split('; ')]
            bleu_hyp = llm_summary.split('; ')
            bleu = sentence_bleu(bleu_ref, bleu_hyp, smoothing_function=smoother.method1)
            
            # Compute ROUGE scores
            rouge = scorer.score(user_summary, llm_summary)
            rouge1 = rouge['rouge1'].fmeasure
            rouge2 = rouge['rouge2'].fmeasure
            rougeL = rouge['rougeL'].fmeasure
            
            # Parse similarity_score
            try:
                similarity = float(row['similarity_score'])
            except (ValueError, KeyError):
                similarity = 0.0
            
            # Add new scores
            row['bleu'] = round(bleu, 4)
            row['rouge1'] = round(rouge1, 4)
            row['rouge2'] = round(rouge2, 4)
            row['rougeL'] = round(rougeL, 4)
            
            # Accumulate totals
            totals['similarity_score'] += similarity
            totals['bleu'] += bleu
            totals['rouge1'] += rouge1
            totals['rouge2'] += rouge2
            totals['rougeL'] += rougeL
            
            writer.writerow(row)
        
        # Write average row
        avg_row = {field: '' for field in fieldnames}
        avg_row['log_entry_index'] = 'AVERAGE'
        
        for key in score_fields:
            avg_row[key] = round(totals[key] / count, 4) if count else 0.0
        
        writer.writerow(avg_row)
    
    print(f"✅ Evaluation complete. Output saved to: {output_file}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python add_metrics_to_csv.py <input_csv> <output_csv>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    add_metrics_to_csv(input_file, output_file)

