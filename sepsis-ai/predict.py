"""Compatibility shim: expose `predict` module name expected by any pickled objects.
This imports the real implementation from `src.predict`.
"""
from src.predict import *  # noqa: F401,F403
