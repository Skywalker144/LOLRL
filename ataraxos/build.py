"""Build the OpenMP extension using the bundled pybind11 headers."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def ensure():
    cpp = ROOT / "cpp"
    target = ROOT / "ataraxos" / ("_arena" + sysconfig.get_config_var("EXT_SUFFIX"))
    sources = sorted(cpp.glob("*.cpp"))
    inputs = sources + list(cpp.glob("*.hpp")) + [Path(__file__)]
    if target.exists() and target.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in inputs):
        return
    torch = importlib.util.find_spec("torch")
    include = Path(torch.origin).parent / "include"
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        output = Path(folder) / target.name
        subprocess.run(
            [os.environ.get("CXX", "g++"), "-O3", "-DNDEBUG", "-std=c++17", "-shared",
             "-fopenmp", "-fPIC", "-fvisibility=hidden", "-I" + sysconfig.get_path("include"),
             "-I" + str(include), *map(str, sources), "-o", str(output)], check=True,
        )
        output.replace(target)


if __name__ == "__main__":
    ensure()
