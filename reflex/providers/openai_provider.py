"""
OpenAI API provider for log summarization.
"""

from typing import Optional

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from .base import LogSummaryLLM


class OpenAIProvider(LogSummaryLLM):
    """
    OpenAI API provider for generating log summaries.
    
    Args:
        api_key: OpenAI API key (or set OPENAI_API_KEY environment variable)
        model: Model name to use (default: "gpt-4")
        temperature: Sampling temperature (default: 0.3)
        max_tokens: Maximum tokens in response (default: 100)
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4",
        temperature: float = 0.3,
        max_tokens: int = 100
    ):
        if OpenAI is None:
            raise ImportError(
                "OpenAI package not installed. Install it with: pip install openai"
            )
        
        # Use provided API key or environment variable
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def summarize(self, log_text: str) -> str:
        """
        Generate a summary using OpenAI API.
        
        Args:
            log_text: The log text to summarize
            
        Returns:
            Generated summary string
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant that summarizes log messages."
                },
                {
                    "role": "user",
                    "content": f"Summarize this log:\n\n{log_text}"
                }
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content.strip()

