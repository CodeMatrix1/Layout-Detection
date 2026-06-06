"""Layout-aware PDF retrieval MVP."""

# Import torch early to avoid DLL conflicts with paddle
try:
    import torch  # noqa: F401
except ImportError:
    pass

__version__ = "0.1.0"
