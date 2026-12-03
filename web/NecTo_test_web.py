"""Run the HTTP tests from the active environment without extra PYTHONPATH."""
import ctypes
import os
from pathlib import Path
import sys
import unittest

if sys.platform.startswith("linux"):
    ctypes.CDLL(None).prctl(15,b"NecTo-WebTests",0,0,0)
suite=unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parent/"tests"))
result=unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
