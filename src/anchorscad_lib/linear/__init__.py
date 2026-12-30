"""Linear algebra package for AnchorSCAD."""

from importlib import metadata as _metadata

from .linear import *

try:
    __version__ = _metadata.version("anchorscad-linear")
except _metadata.PackageNotFoundError:
    __version__ = "unknown"  # Uninstalled source checkout.
