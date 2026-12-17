"""The golden runs through the real engines (skipped where an engine cannot run)."""

import shutil

import pytest

pytest.importorskip("micropolis_world")


def test_micropolis_golden_run():
    from micropolis_world.module_globals import engine_app_path

    try:
        engine_app_path(continuations=True)
    except RuntimeError as e:
        pytest.skip(f"the Micropolis engine is not installed: {e}")
    if shutil.which("node") is None:
        pytest.skip("the Micropolis engine needs Node")
    from fbsim_live import golden

    golden.check("micropolis")
