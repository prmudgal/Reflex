"""
REFLEX: Log Summary Evaluation Framework

A modular framework for evaluating log summaries using LLMs and various similarity metrics.
"""

from .core.evaluator import LogSummaryEvaluator
from .providers.base import LogSummaryLLM
from .providers.openai_provider import OpenAIProvider
from .providers.huggingface_provider import HuggingFaceProvider
from .metrics.similarity import SimilarityMetrics

__version__ = "1.0.0"
__all__ = [
    "LogSummaryEvaluator",
    "LogSummaryLLM",
    "OpenAIProvider",
    "HuggingFaceProvider",
    "SimilarityMetrics",
]

