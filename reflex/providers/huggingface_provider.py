"""
Hugging Face Transformers provider for log summarization.
"""

from typing import Optional

try:
    from transformers import pipeline
except ImportError:
    pipeline = None

from .base import LogSummaryLLM


class HuggingFaceProvider(LogSummaryLLM):
    """
    Hugging Face Transformers provider for generating log summaries.
    
    Args:
        model_name: Hugging Face model name (default: "google/flan-t5-xl")
        max_length: Maximum length of generated summary (default: 100)
        min_length: Minimum length of generated summary (default: 10)
    """
    
    def __init__(
        self,
        model_name: str = "google/flan-t5-xl",
        max_length: int = 100,
        min_length: int = 10
    ):
        if pipeline is None:
            raise ImportError(
                "Transformers package not installed. "
                "Install it with: pip install transformers"
            )
        
        self.model_name = model_name
        self.max_length = max_length
        self.min_length = min_length
        self.generator = pipeline(
            "summarization",
            model=model_name,
            tokenizer=model_name
        )
    
    def summarize(self, log_text: str) -> str:
        """
        Generate a summary using Hugging Face transformers.
        
        Args:
            log_text: The log text to summarize
            
        Returns:
            Generated summary string
        """
        prompt = f"Summarize this log message in one concise sentence:\n\n{log_text}"
        output = self.generator(
            prompt,
            max_length=self.max_length,
            min_length=self.min_length,
            do_sample=False
        )
        
        # Handle different output formats
        summary = output[0].get('summary_text') or output[0].get('generated_text')
        return summary.strip() if summary else "No summary generated."

