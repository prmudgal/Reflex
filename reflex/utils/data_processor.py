"""
Data processing utilities.
"""


def truncate_message(msg: str, max_len: int = 1000) -> str:
    """
    Truncate a message to a maximum length.
    
    Args:
        msg: The message to truncate
        max_len: Maximum length in characters
        
    Returns:
        Truncated message with indicator if truncated
    """
    if len(msg) > max_len:
        return msg[:max_len] + " ... [truncated]"
    return msg

