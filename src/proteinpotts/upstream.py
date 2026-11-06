"""Resolve the architecture shipped with this self-contained release."""
import importlib
import os
import sys
from pathlib import Path


def load_upstream():
    source = Path(__file__).resolve().parents[1]
    module = importlib.import_module("pottsenergy.arch")
    if Path(module.__file__).resolve().parent != source / "pottsenergy":
        raise RuntimeError("PottsEnergy import resolved to a different source")
    return module
