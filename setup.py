"""
Setup configuration for REFLEX package.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text() if readme_file.exists() else ""

setup(
    name="reflex-log-evaluator",
    version="1.0.0",
    description="A modular framework for evaluating log summaries using LLMs",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Your Name",
    author_email="your.email@example.com",
    url="https://github.com/yourusername/reflex",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "sentence-transformers>=2.2.0",
        "transformers>=4.30.0",
    ],
    extras_require={
        "openai": ["openai>=1.0.0"],
        "metrics": [
            "scikit-learn>=1.3.0",
            "rouge-score>=0.1.2",
            "bert-score>=0.3.13",
            "nltk>=3.8",
        ],
        "plotting": [
            "matplotlib>=3.7.0",
            "numpy>=1.24.0",
        ],
        "all": [
            "openai>=1.0.0",
            "scikit-learn>=1.3.0",
            "rouge-score>=0.1.2",
            "bert-score>=0.3.13",
            "nltk>=3.8",
            "matplotlib>=3.7.0",
            "numpy>=1.24.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    keywords="log summarization, llm, evaluation, nlp, similarity",
)

