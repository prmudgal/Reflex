"""
Unit tests for LogSummaryEvaluator.
"""

import unittest
from unittest.mock import Mock, patch
from reflex import LogSummaryEvaluator
from reflex.providers.base import LogSummaryLLM


class MockLLMProvider(LogSummaryLLM):
    """Mock LLM provider for testing."""
    
    def summarize(self, log_text: str) -> str:
        return "Mock summary"


class TestLogSummaryEvaluator(unittest.TestCase):
    """Test cases for LogSummaryEvaluator."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.llm_provider = MockLLMProvider()
        self.evaluator = LogSummaryEvaluator(self.llm_provider)
    
    def test_evaluate_basic(self):
        """Test basic evaluation functionality."""
        log = "Test log message"
        user_summary = "Test summary"
        
        result = self.evaluator.evaluate(log, user_summary)
        
        self.assertIn("llm_summary", result)
        self.assertIn("user_summary", result)
        self.assertIn("similarity_score", result)
        self.assertEqual(result["user_summary"], user_summary)
        self.assertIsInstance(result["similarity_score"], float)
        self.assertGreaterEqual(result["similarity_score"], 0.0)
        self.assertLessEqual(result["similarity_score"], 1.0)
    
    def test_compute_similarity_score(self):
        """Test similarity score computation."""
        generated = "This is a test summary"
        user_summary = "This is a test summary"
        
        score = self.evaluator.compute_similarity_score(generated, user_summary)
        
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        # Identical summaries should have high similarity
        self.assertGreater(score, 0.9)


if __name__ == "__main__":
    unittest.main()

