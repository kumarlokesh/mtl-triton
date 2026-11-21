"""mtl-triton: a Metal backend for Triton.

The Triton backend entry point (`triton.backends` group, name `metal`) is
registered once compiler.py and driver.py exist. Registering
it earlier would break `import triton`, which imports every registered backend.
"""

__version__ = "0.0.0"
