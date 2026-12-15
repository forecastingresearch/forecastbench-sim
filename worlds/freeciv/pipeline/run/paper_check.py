#!/usr/bin/env python3
"""paper_check.py [--data-root DIR] — check that this code still reproduces the paper's FreeCiv results.

DIR is the paper data archive's data/ folder (default: FBSIM_DATA_ROOT). Rebuilds every turn-1 prompt of run 2 for
each archived model and compares it with the stored request, then rescores the stored replies with score.py --paper
and compares SCORES.md, score_summary.csv and score_items.csv with results/run2_paper/scores_v1. Exits 1 on any
difference. No API calls.
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = Path("datasets/freeciv-source/worlds/freeciv/fbsim_v3")
CLEARED = ("FBSIM_FREECIV_DRAW", "FBSIM_FREECIV_N_CIVS")   # would change the paper's sets or prompts
BATCHED = "results/run2b_2026-09-20/batched"
NATCOND = "results/run2_2026-09-20/natcond"
SCORES = "results/run2_paper/scores_v1"


def check_prompts(data: Path) -> list[str]:
    os.environ["FBSIM_FREECIV_DATA"] = str(data)
    sys.argv = [sys.argv[0], "--paper"]
    sys.path.insert(0, str(HERE))
    import elicit
    elicit.ORDER = "fabio"
    jobs, _ = elicit.build_batches("bank,tails,mirrors,continuous", 50, "grouped", 20)
    bad = []
    for d in sorted((data / BATCHED).iterdir()):
        with gzip.open(d / "calls.jsonl.gz", "rt") as f:
            calls = [json.loads(line) for line in f]
        model = calls[0]["model"]
        want = {f"t1:{b['id']}": [{"role": "user", "content": elicit.user_content(b["prefix"], b["tail"], model)}]
                for b in jobs["t1"]}
        t1 = [c for c in calls if c["call_id"].startswith("t1:")]
        same = sum(1 for c in t1 if c["messages"] == want.get(c["call_id"]))
        if same != len(t1) or len(t1) != len(want):
            bad.append(f"prompts differ for {model}: {same} of {len(t1)} stored, {len(want)} rebuilt")
    print(f"prompts: {len(list((data / BATCHED).iterdir())) - len(bad)} models identical")
    return bad


def check_scores(data: Path) -> list[str]:
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, FBSIM_FREECIV_DATA=str(data))
        subprocess.run([sys.executable, str(HERE / "score.py"), str(data / BATCHED), str(data / NATCOND), "--paper",
                        "--out", tmp, "--boot", "1000", "--seed", "0"], env=env, check=True, stdout=subprocess.DEVNULL)
        for name in ("SCORES.md", "score_summary.csv", "score_items.csv"):
            ref = data / SCORES / name
            if name.endswith("items.csv"):
                with gzip.open(f"{ref}.gz") as f:
                    ref_bytes = f.read()
            else:
                ref_bytes = ref.read_bytes()
            if (Path(tmp) / name).read_bytes() != ref_bytes:
                bad.append(f"{name} differs from {ref}")
    print(f"scores: {3 - len(bad)} of 3 files identical")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", default=os.environ.get("FBSIM_DATA_ROOT"), help="the archive's data/ folder")
    a = ap.parse_args()
    if not a.data_root:
        sys.exit("pass --data-root or set FBSIM_DATA_ROOT")
    data = Path(a.data_root).expanduser() / ARCHIVE
    for k in CLEARED:
        os.environ.pop(k, None)
    bad = check_prompts(data) + check_scores(data)
    for b in bad:
        print("DIFFERS:", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
