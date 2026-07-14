"""Input validation helpers for the Streamlit app."""


def validate_required_key(provider: str, keys: dict[str, str]) -> bool:
    """Return True if the provider's API key is present and non-empty."""
    value = keys.get(provider, "")
    return isinstance(value, str) and bool(value.strip())
