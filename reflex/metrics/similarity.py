"""
Additional similarity metrics for evaluation.

Provides alternative metrics like TF-IDF, ROUGE, BERTScore, and KL divergence.
"""

from typing import List
import numpy as np
from scipy.stats import entropy

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False

try:
    from bert_score import score as bert_score
    BERTSCORE_AVAILABLE = True
except ImportError:
    BERTSCORE_AVAILABLE = False


class SimilarityMetrics:
    """Collection of similarity metrics for log summary evaluation."""
    
    @staticmethod
    def tfidf_cosine(original_logs: List[str], summaries: List[str]) -> List[float]:
        """
        Compute TF-IDF cosine similarity between logs and summaries.
        
        Args:
            original_logs: List of original log texts
            summaries: List of summary texts
            
        Returns:
            List of similarity scores
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError(
                "scikit-learn not installed. Install with: pip install scikit-learn"
            )
        
        vectorizer = TfidfVectorizer()
        scores = []
        for orig, summ in zip(original_logs, summaries):
            tfidf = vectorizer.fit_transform([orig, summ])
            cos_sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
            scores.append(cos_sim)
        return scores
    
    @staticmethod
    def rouge_scores(
        original_logs: List[str], 
        summaries: List[str],
        rouge_types: List[str] = None
    ) -> dict:
        """
        Compute ROUGE scores between logs and summaries.
        
        Args:
            original_logs: List of original log texts
            summaries: List of summary texts
            rouge_types: List of ROUGE types to compute (default: ['rouge1', 'rougeL'])
            
        Returns:
            Dictionary with ROUGE scores
        """
        if not ROUGE_AVAILABLE:
            raise ImportError(
                "rouge-score not installed. Install with: pip install rouge-score"
            )
        
        if rouge_types is None:
            rouge_types = ['rouge1', 'rougeL']
        
        scorer = rouge_scorer.RougeScorer(rouge_types, use_stemmer=True)
        results = {rouge_type: [] for rouge_type in rouge_types}
        
        for orig, summ in zip(original_logs, summaries):
            score = scorer.score(orig, summ)
            for rouge_type in rouge_types:
                results[rouge_type].append(score[rouge_type].fmeasure)
        
        return results
    
    @staticmethod
    def bert_scores(original_logs: List[str], summaries: List[str]) -> List[float]:
        """
        Compute BERTScore F1 between logs and summaries.
        
        Args:
            original_logs: List of original log texts
            summaries: List of summary texts
            
        Returns:
            List of BERTScore F1 scores
        """
        if not BERTSCORE_AVAILABLE:
            raise ImportError(
                "bert-score not installed. Install with: pip install bert-score"
            )
        
        P, R, F1 = bert_score(
            summaries, 
            original_logs, 
            lang="en", 
            rescale_with_baseline=True
        )
        return F1.tolist()
    
    @staticmethod
    def kl_divergence(original_logs: List[str], summaries: List[str]) -> List[float]:
        """
        Compute KL divergence between log and summary token distributions.
        
        Args:
            original_logs: List of original log texts
            summaries: List of summary texts
            
        Returns:
            List of KL divergence scores (lower is better)
        """
        scores = []
        for orig, summ in zip(original_logs, summaries):
            orig_tokens = orig.lower().split()
            summ_tokens = summ.lower().split()
            
            vocab = list(set(orig_tokens + summ_tokens))
            orig_dist = [orig_tokens.count(w) / len(orig_tokens) for w in vocab]
            summ_dist = [summ_tokens.count(w) / len(summ_tokens) for w in vocab]
            
            kl = entropy(orig_dist, summ_dist)
            scores.append(kl)
        return scores

