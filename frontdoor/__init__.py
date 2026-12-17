# ================================================================================================
# WHAT THIS FILE IS: the marker that makes the frontdoor/ folder a Python package, so code elsewhere
# can write `import frontdoor...` or `from frontdoor.router_v2b import RouterV2b`. It also holds a
# version number (not used anywhere else). Nothing to change here.
# ================================================================================================
"""frontdoor: a from-scratch prompt router / intent classifier (<30M parameters)."""

__version__ = "0.1.0"
