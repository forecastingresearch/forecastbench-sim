"""publish-questions and approve against a synthetic curated round in a local folder."""

import gzip
import importlib.util
import json
from pathlib import Path

import pytest
from fbsim_live import cli, context
from fbsim_live.context import JobContext
from fbsim_live.envs import Env
from fbsim_live.jobs import curate_round as cr
from fbsim_live.jobs import publish_questions as pq
from fbsim_live.jobs.gen_micropolis import seeds_in_text
from fbsim_live.paper_trunks import paper_trunks
from fbsim_live.storage import LocalStorage

_spec = importlib.util.spec_from_file_location("curate_fixtures", Path(__file__).with_name("test_curate_round.py"))
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)
D, K = fx.D, fx.K
TODAY = "2027-02-01"
D0 = "2026-12-06"  # an earlier round


@pytest.fixture(autouse=True)
def fixed_today(monkeypatch):
    monkeypatch.setattr(pq, "utc_today", lambda: TODAY)


def complete_bank(storage: LocalStorage) -> None:
    """Make the curate fixtures' bank folders whole, as a generator writes them: arms, numeric blocks, summaries."""
    for wid in fx.world_ids(Path(storage.root)):
        def rows(name, wid=wid):
            return [json.loads(x) for x in (Path(storage.root) / "bank" / wid / name).read_text().splitlines()]

        def write(name, xs, wid=wid):
            storage.write(f"bank/{wid}/{name}", "".join(json.dumps(x) + "\n" for x in xs).encode(), expect="any")

        qs, rs = rows("questions.jsonl"), rows("resolutions.jsonl")
        for q in qs:
            if q["numeric"]:
                q["numeric"] = {"value_type": "int", "unit": None, "quantile_levels": [0.1, 0.5, 0.9],
                                "lower_bound": 0, "upper_bound": None}
        for r in rs:
            if r["summary"]:
                r["summary"] = {"mean": sum(r["outcomes"]) / r["n"],
                                "quantiles": {str(x): pq.quantile(r["outcomes"], x) for x in (0.1, 0.5, 0.9)}}
        write("questions.jsonl", qs)
        write("resolutions.jsonl", rs)
        write("arms.jsonl", [{"arm_id": "a_secret", "world_id": wid, "n": fx.N_CONT, "n_failed": 0}])


def curated(root: Path) -> JobContext:
    """A curated round under root/fbs-private, with an empty public bucket at root/fbs-public."""
    ctx = fx.setup(root / "fbs-private")
    complete_bank(ctx.private)
    wid = cr.curate_round(ctx, D)["worlds"][0]  # one Micropolis world with a trunk log in aux/
    rows = [{"tick": t * 16, "cityPop": 1000 + t, "trafficAverage": t % 7} for t in range(97)]
    ctx.private.write(f"bank/{wid}/aux/trunk_log.jsonl.gz",
                      gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()), expect="any")
    fc = next(w for w in cr.curate_round(ctx, D)["worlds"]
              if json.loads(ctx.private.read(f"bank/{w}/world_params.json")[0])["source"] == "freeciv")
    civs = {"0": "Danish", "1": "Zulu", "2": "Inca", "3": "Maya"}
    sg = {"turns": list(range(1, 61)), "static": {"technology_vector": ["None", "Alphabet", "Bronze"]},
          "tables": {str(t): {"nations": civs, "scores": {p: t * int(p) for p in civs}, "gold": {p: 50 for p in civs},
                              "cities": {p: [1] * (t // 20) for p in civs}, "techs": {p: [1] for p in civs}}
                     for t in range(1, 61)}}
    ctx.private.write(f"bank/{fc}/aux/trunk_sgtables.json.gz", gzip.compress(json.dumps(sg).encode()), expect="any")
    return JobContext(job=pq.JOB, env=ctx.env, commit="abc123", dirty=False, _key=K,
                      buckets={"private": ctx.private, "public": LocalStorage(root / "fbs-public")})


def rd(root: Path) -> Path:
    return root / "fbs-private" / "rounds" / D


def public_file(root: Path) -> Path:
    return root / "fbs-public" / "rounds" / D / f"questions_{D}_fbs.json"


def by_name(root: Path) -> dict:
    return {c["name"]: c for c in json.loads((rd(root) / "checks.json").read_text())["checks"]}


def approve(ctx, **kw):
    return pq.approve(ctx, D, kw.get("by", "Tester"), kw.get("note", ""), yes=True, yes_prod=False)


def staged(root: Path) -> dict:
    return json.loads((rd(root) / f"questions_{D}_fbs.json").read_text())


def restage(root: Path, qset: dict) -> None:
    (rd(root) / f"questions_{D}_fbs.json").write_text(json.dumps(qset, indent=2))


def test_full_flow(tmp_path, capsys):
    ctx = curated(tmp_path)
    m = pq.publish_questions(ctx, D)
    assert m["status"] == pq.WAITING and m["all_blocking_passed"]
    assert all(c["passed"] for c in by_name(tmp_path).values()), by_name(tmp_path)
    assert {"schema.valid", "health.failed_continuations_share_max.micropolis",
            "health.failed_continuations_share_max.freeciv", "resolution.binary_q", "leak.seed_values_in_public_files",
            "reuse.trunks_in_open_rounds", "reuse.paper_trunks", "reuse.used_data"} <= set(by_name(tmp_path))
    page = (rd(tmp_path) / "review" / "index.html").read_text()
    assert "<script" not in page and page.count("<section>") == 4 and "random questions" in page
    pngs = {p.name for p in (rd(tmp_path) / "review").glob("*.png")}
    assert sum(n.endswith("_trunk.png") for n in pngs) == 2 and any("_fan_" in n for n in pngs)
    assert {"q_hist_micropolis.png", "q_hist_freeciv.png"} <= pngs
    assert "No per-turn trunk series" in page  # the FreeCiv worlds have no aux/ here
    assert not (tmp_path / "fbs-public").exists()

    a = approve(ctx, note="looks fine")
    checks_bytes = (rd(tmp_path) / "checks.json").read_bytes()
    assert a == json.loads((rd(tmp_path) / "approval.json").read_text())
    assert a["checks_sha256"] == pq.sha256(checks_bytes) and a["approved_by"] == "Tester"
    assert a["staged_question_set_sha256"] == pq.sha256((rd(tmp_path) / f"questions_{D}_fbs.json").read_bytes())
    assert set(a) == {"round", "approved_by", "approved_at", "checks_sha256", "staged_question_set_sha256", "note"}

    m = pq.publish_questions(ctx, D)
    assert m["status"] == "done" and m["approval"] == a
    assert public_file(tmp_path).read_bytes() == (rd(tmp_path) / f"questions_{D}_fbs.json").read_bytes()
    before = fx.snapshot(tmp_path)
    assert pq.publish_questions(ctx, D) == m  # a rerun after publishing writes nothing
    assert fx.snapshot(tmp_path) == before
    with pytest.raises(pq.PublishQuestionsError, match="already published"):
        approve(ctx)


def test_stale_approval_is_refused(tmp_path):
    ctx = curated(tmp_path)
    pq.publish_questions(ctx, D)
    approve(ctx)
    # The checks were rewritten after approving (a second pass 1): the approval no longer applies.
    (rd(tmp_path) / "approval.json").write_text(json.dumps(
        json.loads((rd(tmp_path) / "approval.json").read_text()) | {"checks_sha256": "0" * 64}))
    m = pq.publish_questions(ctx, D)
    assert m["status"] == pq.WAITING and m["approval_problem"] == "checks.json changed since the approval"
    assert not public_file(tmp_path).exists()
    approve(ctx)
    qset = staged(tmp_path)  # the staged file changed after approving
    qset["questions"][0]["question"] += " (edited)"
    restage(tmp_path, qset)
    m = pq.publish_questions(ctx, D)
    assert m["approval_problem"] == "the staged question set changed since the approval"
    assert not public_file(tmp_path).exists()


def test_failed_blocking_check_blocks_even_an_approval(tmp_path):
    ctx = curated(tmp_path)
    qset = staged(tmp_path)
    qset["questions"][0]["q"] = 0.5
    restage(tmp_path, qset)
    m = pq.publish_questions(ctx, D)
    assert not m["all_blocking_passed"]
    with pytest.raises(pq.PublishQuestionsError, match="cannot override"):
        approve(ctx)
    assert not (rd(tmp_path) / "approval.json").exists()
    checks, stage = (rd(tmp_path) / "checks.json").read_bytes(), (rd(tmp_path) / f"questions_{D}_fbs.json").read_bytes()
    (rd(tmp_path) / "approval.json").write_text(json.dumps(  # written by hand
        {"round": D, "approved_by": "x", "approved_at": "t", "checks_sha256": pq.sha256(checks),
         "staged_question_set_sha256": pq.sha256(stage), "note": ""}))
    with pytest.raises(pq.PublishQuestionsError, match="cannot override"):
        pq.publish_questions(ctx, D)
    assert not public_file(tmp_path).exists()
    assert json.loads((rd(tmp_path) / "manifests" / "publish-questions.json").read_text())["status"] == "failed"


def _seed_in_report(root, ctx):
    qset = staged(root)
    wid = qset["world_reports"][0]["world_id"]
    seed = json.loads((root / "fbs-private" / "bank" / wid / "world_params.json").read_text())["key"]["trunk_seed"]
    qset["world_reports"][0]["text"] += f"\nTrunk seed: {seed:,}."
    restage(root, qset)


def _extra_field(root, ctx):
    qset = staged(root)
    qset["questions"][0]["inclusion_prob"] = 0.25
    restage(root, qset)


def _published_earlier(root, ctx):
    qid = staged(root)["questions"][3]["id"]
    p = root / "fbs-public" / "rounds" / D0 / f"questions_{D0}_fbs.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"round": D0, "world_reports": [], "questions": [{"id": qid, "world_id": "w_other"}]}))


def _trunk_use(root, snapshot_turn, other_round, due, publish):
    wid = staged(root)["questions"][0]["world_id"]
    params = json.loads((root / "fbs-private" / "bank" / wid / "world_params.json").read_text())
    ledger = root / "fbs-private" / "trunks" / f"{params['trunk_id']}.json"
    led = json.loads(ledger.read_text())
    led["uses"].append({"world_id": "w_elsewhere", "round": other_round, "role": "primary",
                        "snapshot_turn": snapshot_turn, "max_resolution_turn": snapshot_turn + 10, "created": "t"})
    ledger.write_text(json.dumps(led))
    cfg = root / "fbs-private" / "rounds" / other_round / "round.json"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps({"round": other_round, "forecast_due_date": due}))
    if publish:
        p = root / "fbs-public" / "rounds" / other_round / f"questions_{other_round}_fbs.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"round": other_round, "world_reports": [], "questions": []}))


def _open_earlier_round(root, ctx):
    _trunk_use(root, 49, D0, TODAY, publish=False)  # due today: not yet past


def _published_later_round(root, ctx):
    _trunk_use(root, 500, "2027-09-05", "2027-09-05", publish=True)


def _paper_trunk(root, ctx):
    wid = staged(root)["questions"][0]["world_id"]
    p = root / "fbs-private" / "bank" / wid / "world_params.json"
    params = json.loads(p.read_text())
    paper = next(e["trunk"] for e in paper_trunks() if e["trunk"]["simulator"] == params["source"])
    params["key"] |= paper
    p.write_text(json.dumps(params))


def _missing_used_data(root, ctx):
    (root / "fbs-private" / "bank" / staged(root)["questions"][0]["world_id"] / "used_data.json").unlink()


def _resolution_mismatch(root, ctx):
    p = rd(root) / f"resolutions_{D}.json"
    res = json.loads(p.read_text())
    e = next(e for e in res["resolutions"] if e["question_type"] == "binary")
    e["resolved_to"] = round(e["resolved_to"] + 0.01, 6)
    p.write_text(json.dumps(res))


def _resolution_missing(root, ctx):
    p = rd(root) / f"resolutions_{D}.json"
    res = json.loads(p.read_text())
    res["resolutions"].pop()
    p.write_text(json.dumps(res))


def _not_done(root, ctx):
    wid = staged(root)["questions"][0]["world_id"]
    (root / "fbs-private" / "bank" / wid / "manifest.json").write_text(json.dumps({"status": "failed"}))


def _failed_share(root, ctx):
    wid = next(w for w in staged(root)["world_reports"] if w["source"] == "micropolis")["world_id"]
    (root / "fbs-private" / "bank" / wid / "arms.jsonl").write_text(json.dumps({"arm_id": "a_x", "n": 90, "n_failed": 10})
                                                                     + "\n")


def _bad_question(root, ctx):
    qset = staged(root)
    qset["questions"][0]["resolution_turn"] += 1
    qset["forecast_due_date"] = "2030-01-01"
    restage(root, qset)


@pytest.mark.parametrize("craft, failing", [
    (_seed_in_report, {"leak.seed_values_in_public_files"}),
    (_extra_field, {"leak.fields_outside_allowlist", "leak.private_fields"}),
    (_published_earlier, {"reuse.ids_in_earlier_question_sets"}),
    (_open_earlier_round, {"reuse.trunks_in_open_rounds"}),
    (_published_later_round, {"reuse.trunks_in_open_rounds"}),
    (_paper_trunk, {"reuse.paper_trunks"}),
    (_missing_used_data, {"reuse.used_data"}),
    (_resolution_mismatch, {"resolution.binary_q"}),
    (_resolution_missing, {"resolution.ids_match"}),
    (_not_done, {"health.worlds_done"}),
    (_failed_share, {"health.failed_continuations_share_max.micropolis"}),
    (_bad_question, {"schema.valid", "schema.matches_round"}),
])
def test_each_check_fails_on_bad_input(tmp_path, craft, failing):
    ctx = curated(tmp_path)
    craft(tmp_path, ctx)
    m = pq.publish_questions(ctx, D)
    checks = by_name(tmp_path)
    assert {n for n, c in checks.items() if not c["passed"]} == failing
    assert not m["all_blocking_passed"] and m["status"] == pq.WAITING
    for n in failing:
        rows = (tmp_path / "fbs-private" / checks[n]["details"]).read_text().splitlines()
        assert rows and checks[n]["details"] == f"rounds/{D}/checks/{n}.jsonl"
    assert m["summary"][1].startswith("  FAILED")
    assert not public_file(tmp_path).exists()


def test_open_earlier_round_blocks_at_publish_time(tmp_path):
    ctx = curated(tmp_path)
    pq.publish_questions(ctx, D)
    approve(ctx)
    _trunk_use(tmp_path, 49, D0, "2027-03-01", publish=False)  # listed later, still open
    with pytest.raises(pq.PublishQuestionsError, match="reuse.trunks_in_open_rounds"):
        pq.publish_questions(ctx, D)
    assert not public_file(tmp_path).exists()
    assert pq.publish_questions(ctx, D, today="2027-03-02")["status"] == "done"  # the checks.json is unchanged


def test_numbers_in_text_matches_the_report_seed_check():
    text = "a 1234567 b 2,345,678 c 3456789,1 d ,4567890 e 5678901, f 16789012 g 7.1234560 h 1,234,5678"
    seeds = [1234567, 2345678, 3456789, 4567890, 5678901, 6789012, 1234560, 1234567, 12345678]
    assert {s for s in seeds if s in pq.numbers_in_text(text)} == set(seeds_in_text(text, seeds))


def test_curate_must_be_done(tmp_path):
    ctx = fx.setup(tmp_path / "fbs-private")
    ctx = JobContext(job=pq.JOB, env=ctx.env, commit="c", dirty=False, _key=K,
                     buckets={"private": ctx.private, "public": LocalStorage(tmp_path / "fbs-public")})
    with pytest.raises(pq.PublishQuestionsError, match="curate-round has not finished"):
        pq.publish_questions(ctx, D)


def test_cli_runs_both_passes(tmp_path, monkeypatch, capsys):
    curated(tmp_path)
    monkeypatch.setenv("FBSIM_LIVE_LOCAL_ID_KEY", K.hex())
    flags = ["--env", "local", "--local-root", str(tmp_path)]
    cli.main([*flags, "publish-questions", "--round", D])
    out = capsys.readouterr().out
    assert "all blocking checks passed" in out and "review/index.html" in out and "waiting for approval" in out
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit, match="--yes"):
        cli.main([*flags, "approve", "--round", D, "--by", "T"])
    cli.main([*flags, "approve", "--round", D, "--by", "T", "--note", "ok", "--yes"])
    assert json.loads((rd(tmp_path) / "approval.json").read_text())["note"] == "ok"
    cli.main([*flags, "publish-questions", "--round", D])
    assert "published" in capsys.readouterr().out and public_file(tmp_path).exists()
    with pytest.raises(SystemExit, match="runs here"):
        cli.main([*flags, "--cloud", "approve", "--round", D])


def test_after_the_due_date_a_person_must_confirm(tmp_path, monkeypatch, capsys):
    curated(tmp_path)
    monkeypatch.setenv("FBSIM_LIVE_LOCAL_ID_KEY", K.hex())
    monkeypatch.setattr(pq, "utc_today", lambda: "2030-01-01")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    command = ["--env", "local", "--local-root", str(tmp_path), "publish-questions", "--round", D]
    with pytest.raises(SystemExit, match="nothing was run"):
        cli.main(command)
    assert "has passed" in capsys.readouterr().err and not (rd(tmp_path) / "checks.json").exists()
    cli.main([*command, "--late"])
    assert (rd(tmp_path) / "checks.json").exists()


@pytest.fixture
def prod(tmp_path, monkeypatch):
    curated(tmp_path)
    prod = Env(name="prod", kind="local", buckets={"private": "fbs-private", "public": "fbs-public"},
               id_key_var="FBSIM_LIVE_LOCAL_ID_KEY")
    monkeypatch.setattr(cli, "load_env_config", lambda name: prod)
    monkeypatch.setattr(context, "check_prod_code", lambda: ("abc123", False))
    monkeypatch.setattr(cli, "check_prod_code", lambda: ("abc123", False))
    monkeypatch.setenv("FBSIM_LIVE_LOCAL_ID_KEY", K.hex())
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    return ["--env", "prod", "--local-root", str(tmp_path)]


def test_prod_refuses_without_confirmation(prod, tmp_path):
    with pytest.raises(SystemExit, match="--yes-prod"):
        cli.main([*prod, "publish-questions", "--round", D])
    assert not (rd(tmp_path) / "checks.json").exists()
    cli.main([*prod, "--yes-prod", "publish-questions", "--round", D])
    with pytest.raises(SystemExit, match="--yes-prod"):
        cli.main([*prod, "approve", "--round", D, "--by", "T", "--yes"])  # --yes is not enough for prod
    assert not (rd(tmp_path) / "approval.json").exists()
    cli.main([*prod, "--yes-prod", "approve", "--round", D, "--by", "T"])
    with pytest.raises(SystemExit, match="--yes-prod"):
        cli.main([*prod, "publish-questions", "--round", D])
    assert not public_file(tmp_path).exists()
    cli.main([*prod, "--yes-prod", "publish-questions", "--round", D])
    m = json.loads((rd(tmp_path) / "manifests" / "publish-questions.json").read_text())
    assert m["status"] == "done" and m["prod_confirmed"] == "--yes-prod" and public_file(tmp_path).exists()


def test_review_location_fetches_the_folder_contents(tmp_path):
    class Bucket:
        root = "gs://b/p"

    assert pq.review_location(Bucket(), D) == (
        f"mkdir -p fbs-review-{D} && gcloud storage cp -r 'gs://b/p/rounds/{D}/review/*' fbs-review-{D}/"
        f" && open fbs-review-{D}/index.html")
    local = LocalStorage(tmp_path)
    assert pq.review_location(local, D) == f"{local.root}/rounds/{D}/review/index.html"


def test_numeric_questions_need_a_scale(tmp_path):
    ctx = curated(tmp_path)
    path = cr.resolution_set_path(D)
    res = json.loads(ctx.private.read(path)[0])
    numeric = [r for r in res["resolutions"] if r["question_type"] == "numeric"]
    assert {(r["source"], r["scale"]) for r in numeric if r["template_family"] in ("score", "cityPop")} == {
        ("freeciv", 70), ("micropolis", 20_048)}  # the constant; the mean of 20,000 to 20,096
    del numeric[0]["scale"]
    ctx.private.write(path, json.dumps(res).encode(), expect="any")
    assert not pq.publish_questions(ctx, D)["all_blocking_passed"]
    assert by_name(tmp_path)["resolution.numeric_scale"]["value"] == 1
