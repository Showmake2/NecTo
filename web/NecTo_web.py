"""Source checkout launcher; keeps Linux process argv and comm identifiable."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sources = [str(ROOT / "src"), str(ROOT.parent / "code" / "src")]
# A custom argv0 can change CPython's prefix discovery. Preserve the current
# environment's already-expanded search paths, including .pth/editable entries.
search = sources + [str(Path(p).resolve()) for p in sys.path if p]
os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(search))
sys.path[:0] = sources
from necto_web.server import main

if __name__ == "__main__":
    main()
