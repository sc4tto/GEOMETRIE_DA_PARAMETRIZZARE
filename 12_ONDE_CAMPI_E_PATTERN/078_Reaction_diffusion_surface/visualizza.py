from __future__ import annotations

from pathlib import Path
import sys


def find_atlas_root(start: Path) -> Path:
    current = start.resolve()
    for parent in [current, *current.parents]:
        if (parent / "_common" / "geometry_viewer.py").exists():
            return parent
    raise RuntimeError("Non trovo _common/geometry_viewer.py nella radice dell'atlante.")


SHAPE_DIR = Path(__file__).resolve().parent
ATLAS_ROOT = find_atlas_root(SHAPE_DIR)

sys.path.insert(0, str(ATLAS_ROOT / "_common"))

from geometry_viewer import main  # noqa: E402


if __name__ == "__main__":
    main(SHAPE_DIR)
