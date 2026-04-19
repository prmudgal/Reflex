"""
Base class for LLM providers.

All LLM providers must implement this interface to be used with the evaluator.
"""

from abc import ABC, abstractmethod


class LogSummaryLLM(ABC):
    """Abstract base class for log summary LLM providers."""
    
    @abstractmethod
    def summarize(self, log_text: str) -> str:
        """
        Generate a summary from log text.
        
        Args:
            log_text: The log text to summarize
            
        Returns:
            A summary string of the log text
        """
        pass

