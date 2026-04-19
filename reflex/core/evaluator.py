"""
Log Summary Evaluator

Evaluates log summaries by comparing LLM-generated summaries with user-provided summaries
using semantic similarity metrics.
"""

import torch
from sentence_transformers import SentenceTransformer, util
from typing import Dict, Optional, Union

from ..providers.base import LogSummaryLLM


class LogSummaryEvaluator:
    """
    Evaluates log summaries using LLM providers and similarity metrics.
    
    This class generates summaries from log text using an LLM provider and
    compares them with user-provided summaries using semantic similarity.
    
    Args:
        llm: An LLM provider that implements the LogSummaryLLM interface
        embedding_model: Name of the sentence transformer model for embeddings
            (default: "all-MiniLM-L6-v2")
    """
    
    def __init__(
        self, 
        llm: LogSummaryLLM, 
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        self.llm = llm
        self.embedder = SentenceTransformer(embedding_model)
    
    def compute_similarity_score(
        self, 
        generated: str, 
        user_summary: str
    ) -> float:
        """
        Compute cosine similarity between generated and user summaries.
        
        Args:
            generated: The LLM-generated summary
            user_summary: The user-provided reference summary
            
        Returns:
            Similarity score between 0 and 1 (higher is more similar)
        """
        emb1 = self.embedder.encode(generated, convert_to_tensor=True)
        emb2 = self.embedder.encode(user_summary, convert_to_tensor=True)
        emb1 = torch.nn.functional.normalize(emb1, p=2, dim=0)
        emb2 = torch.nn.functional.normalize(emb2, p=2, dim=0)
        score = util.cos_sim(emb1, emb2).item()
        return score
    
    def evaluate(
        self, 
        log_text: str, 
        user_summary: str
    ) -> Dict[str, Union[str, float]]:
        """
        Evaluate a log summary by generating an LLM summary and comparing it.
        
        Args:
            log_text: The original log text to summarize
            user_summary: The reference summary to compare against
            
        Returns:
            Dictionary containing:
                - llm_summary: The generated summary from the LLM
                - user_summary: The reference summary
                - similarity_score: The similarity score (0-1)
        """
        llm_summary = self.llm.summarize(log_text)
        score = self.compute_similarity_score(llm_summary, user_summary)
        return {
            "llm_summary": llm_summary,
            "user_summary": user_summary,
            "similarity_score": round(score, 4)
        }

