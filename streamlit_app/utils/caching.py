"""LLM-call caching wrappers."""

import functools
import hashlib
import json
from collections.abc import Callable
from typing import Any


def make_cache_key(func_name: str, *args: Any, **kwargs: Any) -> str:
    """Create a deterministic cache key from function arguments."""
    payload = {"func": func_name, "args": args, "kwargs": kwargs}
    serialized = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()


def cache_llm_call(ttl_seconds: int = 3600) -> Callable:
    """Decorator that caches a function using Streamlit's cache_data.

    The wrapped function must be hashable by Streamlit. This wrapper exists so
    the underlying cache key logic can be unit-tested independently.
    """
    import streamlit as st

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Use Streamlit's cache_data with a deterministic key when possible.
            @st.cache_data(ttl=ttl_seconds, show_spinner=False)
            def _cached(_func_name: str, *_args: Any, **_kwargs: Any) -> Any:
                return func(*_args, **_kwargs)

            return _cached(func.__name__, *args, **kwargs)

        return wrapper

    return decorator
