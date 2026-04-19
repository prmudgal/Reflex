"""
File parsing utilities for log and summary data.
"""

import re
from typing import List, Tuple


def parse_log_summary_pairs(file_path: str) -> List[Tuple[str, str]]:
    """
    Parse log-summary pairs from a file.
    
    Expected format:
        #1#
        <log text>
        #summary:#
        <summary text>
        #2#
        ...
    
    Args:
        file_path: Path to the input file
        
    Returns:
        List of (log, summary) tuples
    """
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Split based on `#number#` header
    entries = re.split(r"#\d+#", content)
    parsed_pairs = []
    
    for entry in entries:
        if not entry.strip():
            continue
        try:
            log, summary = entry.strip().split("#summary:#")
            parsed_pairs.append((log.strip(), summary.strip()))
        except ValueError:
            print("⚠️  Skipping malformed entry.")
            continue
    
    return parsed_pairs


def load_logs_and_summaries(filepath: str) -> Tuple[List[str], List[str]]:
    """
    Load logs and summaries from a file, returning separate lists.
    
    Args:
        filepath: Path to the input file
        
    Returns:
        Tuple of (logs list, summaries list)
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    pattern = r"#\d+#\s*(.*?)\s*#summary:#\s*(.*?)(?=\n#\d+#|$)"
    matches = re.findall(pattern, content, re.DOTALL)
    
    logs = [log.strip() for log, _ in matches]
    summaries = [summary.strip() for _, summary in matches]
    return logs, summaries

