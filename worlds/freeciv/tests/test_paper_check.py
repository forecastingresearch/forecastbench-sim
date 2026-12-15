"""The paper's FreeCiv prompts and scores, rebuilt from its data archive (FBSIM_DATA_ROOT); skipped without it."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "pipeline" / "run" / "paper_check.py"
ROOT = os.environ.get("FBSIM_DATA_ROOT")


@pytest.mark.skipif(not ROOT or not (Path(ROOT).expanduser() / "datasets/freeciv-source").is_dir(),
                    reason="set FBSIM_DATA_ROOT to the paper data archive's data/ folder")
def test_paper_reproduced():
    r = subprocess.run([sys.executable, str(SCRIPT), "--data-root", ROOT], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
