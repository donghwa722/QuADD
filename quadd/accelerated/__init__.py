"""Optional CPU implementation for the four-qubit collision experiment.

Run `python3 quadd/accelerated/adjoint.py --build` once from the repository
root before constructing a model. Importing this package never invokes a compiler.
"""
from .backend import FourQubitQuADD, full_query_update

__all__ = ["FourQubitQuADD", "full_query_update"]
