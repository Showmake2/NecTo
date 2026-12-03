"""Name the actual Linux executable before the model allocates CPU/GPU state."""
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import sys


def establish_identity():
    if not sys.platform.startswith("linux"):
        return
    label = "NecTo-Web"
    actual = Path("/proc/self/exe").resolve()
    argv0 = Path("/proc/self/cmdline").read_bytes().split(b"\0")[0].decode()
    if actual.name != label or Path(argv0).name != label:
        runtime = Path(os.environ.get("NECTO_RUNTIME_DIR", str(Path.cwd()/".NecTo-runtime"))).resolve()
        binary = runtime / "bin" / label
        binary.parent.mkdir(parents=True, exist_ok=True)
        source = Path(sys.executable).resolve()
        digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if not binary.exists() or digest(binary) != digest(source):
            pending = binary.with_name(binary.name+f".{os.getpid()}.pending")
            shutil.copyfile(source, pending)
            pending.chmod(0o755)
            os.replace(pending, binary)
        env = dict(os.environ)
        # A copied executable changes CPython's venv/prefix discovery. Preserve
        # the original interpreter's resolved paths, including editable .pth
        # entries, and its base standard-library prefix across exec.
        env["PYTHONPATH"] = os.pathsep.join(str(Path(path or os.getcwd()).resolve()) for path in sys.path)
        env["PYTHONHOME"] = sys.base_prefix
        env["NECTO_RUNTIME_DIR"] = str(runtime)
        os.execve(binary, [str(binary), "-m", "necto_web", *sys.argv[1:]], env)
    ctypes.CDLL(None).prctl(15, label.encode(), 0, 0, 0)
