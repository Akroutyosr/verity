import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def demo_paths() -> tuple[Path, Path]:
    db = ROOT / "data" / "demo.duckdb"
    truths = ROOT / "data" / "planted_truths.json"
    if not db.exists() or not truths.exists():
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "make_demo_data.py")],
            cwd=ROOT,
            check=True,
        )
    return db, truths
