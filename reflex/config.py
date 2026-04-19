"""
Configuration settings for REFLEX.

This module provides default configuration values and environment variable handling.
"""

import os
from typing import Optional


class Config:
    """Configuration class for REFLEX settings."""
    
    # Default embedding model
    DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    
    # Default Hugging Face model
    DEFAULT_HF_MODEL = "facebook/bart-large-cnn"
    
    # Default OpenAI model
    DEFAULT_OPENAI_MODEL = "gpt-4"
    
    # Default log truncation length
    DEFAULT_MAX_LOG_LENGTH = 1000
    
    # OpenAI API key (from environment or None)
    @staticmethod
    def get_openai_api_key() -> Optional[str]:
        """Get OpenAI API key from environment variable."""
        return os.getenv("OPENAI_API_KEY")
    
    # Temperature for OpenAI
    DEFAULT_TEMPERATURE = 0.3
    
    # Max tokens for OpenAI
    DEFAULT_MAX_TOKENS = 100

