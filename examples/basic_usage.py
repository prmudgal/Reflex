"""
Basic usage example for REFLEX log summary evaluator.

This example demonstrates how to use REFLEX to evaluate log summaries
using different LLM providers.
"""

from reflex import (
    LogSummaryEvaluator,
    OpenAIProvider,
    HuggingFaceProvider
)


def main():
    # Sample log and user summary
    log = "2025-06-30 12:45:03 ERROR: AuthService failed to validate token. JWT expired."
    user_summary = "JWT expired during token check in AuthService"
    
    # Example 1: Using Hugging Face BART model
    print("=== Example 1: Hugging Face BART ===")
    llm_provider = HuggingFaceProvider(model_name="facebook/bart-large-cnn")
    evaluator = LogSummaryEvaluator(llm_provider)
    result = evaluator.evaluate(log, user_summary)
    
    print(f"LLM Summary: {result['llm_summary']}")
    print(f"User Summary: {result['user_summary']}")
    print(f"Similarity Score: {result['similarity_score']}\n")
    
    # Example 2: Using Hugging Face Flan-T5 (commented out - requires API key)
    # print("=== Example 2: OpenAI GPT-4 ===")
    # llm_provider = OpenAIProvider(api_key="your-api-key", model="gpt-4")
    # evaluator = LogSummaryEvaluator(llm_provider)
    # result = evaluator.evaluate(log, user_summary)
    # print(f"LLM Summary: {result['llm_summary']}")
    # print(f"Similarity Score: {result['similarity_score']}\n")


if __name__ == "__main__":
    main()

