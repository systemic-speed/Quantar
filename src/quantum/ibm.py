"""Compatibility shim: IBM Quantum is now a preset of the multi-backend layer.

Use ``quantum.IBMBackend`` or ``quantum.create_remote_backend("ibm", ...)`` for
new code. This module stays so older imports keep working.
"""

from quantum.remote_backends import IBMBackend

__all__ = ["IBMBackend"]
