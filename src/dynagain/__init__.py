"""dynagain - Dynamic gain analysis for neuronal spike data."""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("dynagain")
except PackageNotFoundError:
    __version__ = "0.2.0"  # fallback for editable / non-installed usage
