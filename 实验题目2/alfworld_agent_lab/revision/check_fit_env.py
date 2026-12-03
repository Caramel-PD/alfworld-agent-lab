"""Exit successfully if this interpreter has the pinned CPU training dependencies."""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

def ready():
    if sys.version_info[:2] != (3, 11):
        return False
    specs = Path(__file__).with_name("requirements-fit.txt").read_text(encoding="ascii").splitlines()
    try:
        return all(version(name) == pinned for name, pinned in (s.split("==") for s in specs if s))
    except PackageNotFoundError:
        return False

if __name__ == "__main__":
    sys.exit(0 if ready() else 1)
