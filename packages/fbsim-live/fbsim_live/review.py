"""The review page publish-questions writes for people: rounds/<D>/review/index.html with PNGs next to it."""

import gzip
import html
import io
import json
import random
import re
from collections import defaultdict

from fbsim_live.context import JobContext
from fbsim_live.jobs.list_worlds import bank_path
from fbsim_live.jobs.publish_questions import quantile
from fbsim_live.worlds import MICROPOLIS_NUMERIC_TEMPLATES

MICROPOLIS_TICKS_PER_TURN = 16  # micropolis_world's TICKS_PER_TURN; the base image does not install it
FREECIV_METRICS = ("score", "cities", "techs", "gold")
N_RANDOM = 10
LEVELS = (0.1, 0.25, 0.5, 0.75, 0.9)
# Colors: the reference categorical order; this round in slot 1, earlier rounds in a neutral gray.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRAY, INK, MUTED = "#8a8a8a", "#191919", "#666666"
HIDDEN_KEY_FIELDS = ("trunk_seed", "kind", "version", "simulator", "snapshot_turn")  # seeds stay off the page


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "lines.linewidth": 1.5, "legend.frameon": False})
    return plt


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", metadata={"Software": None})
    _plt().close(fig)
    return buf.getvalue()


def _rows(ctx: JobContext, path: str) -> list[dict]:
    got = ctx.private.read(path)
    return [] if got is None else [json.loads(x) for x in got[0].decode().splitlines() if x.strip()]


def _gz_json(ctx: JobContext, path: str):
    got = ctx.private.read(path)
    return None if got is None else json.loads(gzip.decompress(got[0]))


# ---------------------------------------------------------------- trunk series


def trunk_series(ctx: JobContext, wid: str, source: str) -> dict[tuple, tuple[list, list]] | None:
    """(metric, civ or None) -> (turns, values) of the trunk up to the snapshot, from aux/; None if aux lacks them."""
    if source == "micropolis":
        got = ctx.private.read(bank_path(wid, "aux/trunk_log.jsonl.gz"))
        if got is None:
            return None
        rows = [json.loads(x) for x in gzip.decompress(got[0]).splitlines() if x.strip()]
        by_turn = {r["tick"] // MICROPOLIS_TICKS_PER_TURN: r for r in rows if "tick" in r}
        turns = sorted(by_turn)
        return {(m, None): (turns, [by_turn[t][m] for t in turns]) for m in MICROPOLIS_NUMERIC_TEMPLATES
                if turns and all(m in by_turn[t] for t in turns)} or None
    if source == "freeciv":
        sg = _gz_json(ctx, bank_path(wid, "aux/trunk_sgtables.json.gz"))
        if not sg:
            return None
        turns, tv = sg["turns"], sg["static"]["technology_vector"]
        last = sg["tables"][str(turns[-1])]
        players = sorted((p for p in last.get("nations", {}) if p.isdigit()), key=int)
        n_players = (_rows_json(ctx, bank_path(wid, "world_params.json")) or {}).get("key", {}).get("n_players")
        players = [p for p in players if n_players is None or int(p) < n_players]
        out = {}
        for p in players:
            civ = last["nations"].get(p) or f"Player {p}"
            vals = defaultdict(list)
            for t in turns:
                tb = sg["tables"][str(t)]
                vals["score"].append(tb["scores"].get(p) or 0)
                vals["gold"].append(tb["gold"].get(p, 0))
                vals["cities"].append(len(tb["cities"].get(p) or []))
                vals["techs"].append(sum(1 for i in tb["techs"].get(p, [])
                                         if str(i).isdigit() and 0 < int(i) < len(tv)))
            out |= {(m, civ): (list(turns), vals[m]) for m in FREECIV_METRICS}
        return out or None
    return None


def _rows_json(ctx: JobContext, path: str):
    got = ctx.private.read(path)
    return None if got is None else json.loads(got[0])


def trunk_figure(series: dict, source: str, snapshot: int) -> bytes:
    plt = _plt()
    metrics = sorted({m for m, _ in series}, key=lambda m: (FREECIV_METRICS + MICROPOLIS_NUMERIC_TEMPLATES).index(m))
    cols = min(3, len(metrics))
    rows = -(-len(metrics) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.3 * rows), squeeze=False)
    civs = sorted({c for _, c in series if c is not None})
    for ax, m in zip(axes.flat, metrics, strict=False):
        for (mm, civ), (turns, values) in sorted(series.items(), key=lambda kv: str(kv[0])):
            if mm == m:
                color = SERIES[civs.index(civ) % len(SERIES)] if civ else SERIES[0]
                ax.plot(turns, values, color=color, label=civ)
        ax.set_title(m, loc="left", color=INK)
        ax.set_xlim(right=snapshot)
    for ax in list(axes.flat)[len(metrics):]:
        ax.axis("off")
    if civs:
        axes.flat[0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"trunk up to the snapshot (turn {snapshot})", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    return _png(fig)


# ---------------------------------------------------------------- fan charts


def fan_figure(title: str, snapshot: int, points: list[tuple[int, list, bool]], trunk: tuple | None) -> bytes:
    """points: (resolution turn, outcomes, selected) per horizon of a question group."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    points = sorted(points)
    xs = [snapshot] + [t for t, _, _ in points]
    q = {lv: [quantile(o, lv) for _, o, _ in points] for lv in LEVELS}
    start = trunk[1][trunk[0].index(snapshot)] if trunk and snapshot in trunk[0] else None
    pad = (lambda v: [start, *v]) if start is not None else (lambda v: v)
    xx = xs if start is not None else xs[1:]
    ax.fill_between(xx, pad(q[0.1]), pad(q[0.9]), color=SERIES[0], alpha=0.18, linewidth=0, label="10-90%")
    ax.fill_between(xx, pad(q[0.25]), pad(q[0.75]), color=SERIES[0], alpha=0.35, linewidth=0, label="25-75%")
    ax.plot(xx, pad(q[0.5]), color=SERIES[0], marker="o", markersize=3, label="median")
    sel = [(t, m) for (t, _, s), m in zip(points, q[0.5], strict=True) if s]
    if sel:
        ax.plot(*zip(*sel, strict=True), linestyle="none", marker="o", markersize=8, markerfacecolor="none",
                markeredgecolor=INK, markeredgewidth=1.2, label="asked")
    if trunk:
        ax.plot(trunk[0], trunk[1], color=INK, linewidth=1.2, label="trunk")
    ax.axvline(snapshot, color=GRAY, linestyle="--", linewidth=0.8)
    ax.set_title(title, loc="left", color=INK, fontsize=8)
    ax.set_xlabel("turn")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return _png(fig)


# ---------------------------------------------------------------- q histograms


def earlier_selected_q(ctx: JobContext, d: str) -> dict[tuple, list[float]]:
    """(source, template family) -> selected binary q of every earlier round in this environment."""
    out = defaultdict(list)
    for path in ctx.private.list("rounds"):
        m = re.fullmatch(r"rounds/([^/]+)/selection\.jsonl", path)
        if m and m.group(1) < d:
            for r in _rows(ctx, path):
                if r.get("selected") and r.get("question_type") == "binary" and r.get("q") is not None:
                    out[(r["source"], r["template_family"])].append(r["q"])
    return out


def histogram_figure(source: str, mine: dict[str, list[float]], earlier: dict[str, list[float]]) -> bytes:
    plt = _plt()
    fams = sorted(mine)
    cols = min(4, len(fams))
    rows = -(-len(fams) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 1.9 * rows), squeeze=False)
    bins = [i / 20 for i in range(21)]
    for ax, f in zip(axes.flat, fams, strict=False):
        ax.hist(mine[f], bins=bins, density=True, color=SERIES[0], edgecolor="white", linewidth=0.5,
                label="this round")
        if earlier.get(f):
            ax.hist(earlier[f], bins=bins, density=True, histtype="step", color=GRAY, linewidth=1.5,
                    label="earlier rounds")
        ax.set_title(f"{f}  (n={len(mine[f])}, earlier {len(earlier.get(f, []))})", loc="left", fontsize=7,
                     color=INK)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
    for ax in list(axes.flat)[len(fams):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"{source}: q of the selected binary questions, by template family (density)", x=0.01,
                 ha="left", color=INK)
    fig.tight_layout()
    return _png(fig)


# ---------------------------------------------------------------- page


CSS = """body{font-family:-apple-system,Helvetica,Arial,sans-serif;color:#191919;max-width:1100px;margin:2em auto;
padding:0 1em;line-height:1.4}table{border-collapse:collapse;font-size:13px}td,th{border-bottom:1px solid #ddd;
padding:3px 8px;text-align:left;vertical-align:top}.fail{color:#b00020;font-weight:bold}.ok{color:#1b5e20}
pre{white-space:pre-wrap;background:#f6f6f6;padding:1em;font-size:12px;max-height:40em;overflow:auto}
img{max-width:100%}.note{color:#666}section{border-top:2px solid #ccc;margin-top:2em}"""


def _e(x) -> str:
    return html.escape(str(x))


def _world_label(params: dict) -> str:
    key = params.get("key") or {}
    fields = ", ".join(f"{k} {v}" for k, v in key.items() if k not in HIDDEN_KEY_FIELDS)
    return f"{params.get('source')} ({fields}), {params.get('role')}"


def review_files(ctx: JobContext, data, checks: dict) -> dict[str, bytes]:
    """index.html and its PNGs, by file name."""
    d = data.d
    qset = data.qset if isinstance(data.qset, dict) else {}
    questions = {q["id"]: q for q in qset.get("questions", []) if isinstance(q, dict) and "id" in q}
    reports = {r.get("world_id"): r for r in qset.get("world_reports", []) if isinstance(r, dict)}
    res = {e["id"]: e for e in data.resolution_set.get("resolutions", [])}
    files: dict[str, bytes] = {}
    body = [f"<h1>Round {_e(d)}: review before publication</h1>",
            (f"<p>Forecast due date {_e(data.cfg.get('forecast_due_date'))}. Staged question set"
             f" <code>{_e(qset.get('question_set'))}</code> (sha256 <code>{_e(data.staged_sha256)}</code>),"
             f" {len(questions)} questions from {len(reports)} worlds; {len(data.worlds)} worlds used.</p>")]

    status = ("all blocking checks passed" if checks["all_blocking_passed"]
              else "<span class=fail>a blocking check FAILED: this round cannot be published</span>")
    body.append(f"<h2>Checks</h2><p>{status}. <code>checks.json</code> created {_e(checks['created'])}."
                " The similarity check (a lookup forecaster fit on earlier rounds) is not built yet.</p><table>"
                "<tr><th>check</th><th>value</th><th>needs</th><th></th><th>failing rows</th></tr>")
    for c in sorted(checks["checks"], key=lambda c: c["passed"]):
        body.append(f"<tr><td>{_e(c['name'])}</td><td>{_e(c['value'])}</td><td>{_e(c['op'])} {_e(c['threshold'])}"
                    f"</td><td class={'ok' if c['passed'] else 'fail'}>{'passed' if c['passed'] else 'FAILED'}</td>"
                    f"<td>{_e(c['details'] or '')}</td></tr>")
    body.append("</table>")

    body.append("<h2>q of the binary questions, by template family</h2>")
    earlier = earlier_selected_q(ctx, d)
    if not earlier:
        body.append("<p class=note>No earlier round in this environment has a selection.jsonl to compare with.</p>")
    by_source = defaultdict(lambda: defaultdict(list))
    for e in res.values():
        if e.get("question_type") == "binary" and e.get("resolved_to") is not None:
            by_source[e["source"]][e["template_family"]].append(e["resolved_to"])
    for source, fams in sorted(by_source.items()):
        name = f"q_hist_{source}.png"
        files[name] = histogram_figure(source, fams, {f: earlier.get((source, f), []) for f in fams})
        body.append(f'<img src="{name}" alt="q histograms for {_e(source)}">')

    for w in data.worlds:
        body += world_section(ctx, d, w, questions, res, reports, files)
    page = (f"<!DOCTYPE html><html><head><meta charset=utf-8><title>Review {_e(d)}</title><style>{CSS}</style>"
            "</head><body>" + "\n".join(body) + "</body></html>")
    return {"index.html": page.encode("utf-8"), **files}


def world_section(ctx, d: str, w: dict, questions: dict, res: dict, reports: dict, files: dict) -> list[str]:
    wid, params = w["world_id"], w["params"] or {}
    source, S = params.get("source"), params.get("snapshot_turn")
    mine = sorted(qid for qid, q in questions.items() if q.get("world_id") == wid)
    out = [(f'<section><h2 id="{_e(wid)}">{_e(wid)}</h2><p>{_e(_world_label(params))}; snapshot turn {_e(S)};'
            f" bank status {_e((w['manifest'] or {}).get('status'))}; {len(mine)} questions asked.</p>")]

    series = trunk_series(ctx, wid, source)
    out.append("<h3>Trunk</h3>")
    if series:
        name = f"{wid}_trunk.png"
        files[name] = trunk_figure(series, source, S)
        out.append(f'<img src="{name}" alt="trunk series">')
    else:
        what = {"micropolis": "aux/trunk_log.jsonl.gz", "freeciv": "aux/trunk_sgtables.json.gz"}.get(source, "aux/")
        out.append(f"<p class=note>No per-turn trunk series: {_e(what)} is missing or holds none.</p>")

    numeric = [questions[q] for q in mine if questions[q].get("question_type") == "numeric"]
    if numeric:
        out.append("<h3>Continuations of the metrics numeric questions ask about</h3>"
                   "<p class=note>Quantiles of the outcomes at each horizon of the question's group (all horizons"
                   " the bank holds); circled: the horizons asked.</p>")
        bank_q = {q["id"]: q for q in _rows(ctx, bank_path(wid, "questions.jsonl"))}
        bank_r = {r["id"]: r for r in _rows(ctx, bank_path(wid, "resolutions.jsonl"))}
        groups = defaultdict(list)
        for q in bank_q.values():
            groups[q["group_id"]].append(q)
        asked = {q["id"] for q in numeric}
        for i, gid in enumerate(sorted({q["group_id"] for q in numeric})):
            members = groups.get(gid) or [q for q in numeric if q["group_id"] == gid]
            points = [(q["resolution_turn"], (bank_r.get(q["id"]) or res.get(q["id"]) or {}).get("outcomes") or [],
                       q["id"] in asked) for q in members]
            points = [p for p in points if p[1] and None not in p[1]]
            if not points:
                continue
            first = bank_q.get(members[0]["id"], members[0])
            p = first.get("params") or {}
            metric = p.get("metric") or first.get("template_family") or first.get("template_id", "").split(".")[-1]
            trunk = (series or {}).get((metric, p.get("civ")))
            name = f"{wid}_fan_{i}.png"
            files[name] = fan_figure(f"{first.get('template_id')} {p.get('civ') or ''}".strip(), S, points, trunk)
            out.append(f'<img src="{name}" alt="fan chart {_e(metric)}">')

    out.append(f"<h3>{min(N_RANDOM, len(mine))} random questions</h3>")
    if mine:
        picked = sorted(random.Random(f"{d}/{wid}").sample(mine, min(N_RANDOM, len(mine))))
        out.append("<table><tr><th>question</th><th>horizon</th><th>q / median</th></tr>")
        for qid in picked:
            q, e = questions[qid], res.get(qid, {})
            val = (e.get("resolved_to") if q.get("question_type") == "binary"
                   else (e.get("summary") or {}).get("quantiles", {}).get("0.5"))
            out.append(f"<tr><td>{_e(q.get('question'))}<br><span class=note>{_e(qid)}</span></td>"
                       f"<td>{_e(q.get('horizon'))}</td><td>{_e(f'{val:.3g}' if isinstance(val, int | float) else val)}"
                       "</td></tr>")
        out.append("</table>")
    else:
        out.append("<p class=note>No question of this world was drawn.</p>")

    text = (reports.get(wid) or {}).get("text") or (_rows_json(ctx, bank_path(wid, "world_report.json")) or {}).get(
        "text")
    out.append("<h3>World report</h3>" + (f"<pre>{_e(text)}</pre>" if text else "<p class=note>No report.</p>")
               + "</section>")
    return out
