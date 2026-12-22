"""Puts the training sub-folders on sys.path, so every script can import the others by module name from any folder."""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
for _d in ("sim", "data_prep", "datasets", "models", "train", "evaluation", "export", "viz"):
    _p = os.path.join(ROOT, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
