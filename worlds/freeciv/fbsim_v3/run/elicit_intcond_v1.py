#!/usr/bin/env python3
"""elicit_intcond_v1.py --run BASE [--label main] [--models NAME,...] [--workers W] [--limit N] [--reask 1] [--dry-run]
— ask the interventional-conditional cells (draw_intcond_v1.py) in two turns, one question per conversation.

Turn 1 (arm t1ic): question A alone, with the run-1 single-question texts of elicit_natcond_v1.py and the base run's
fork-turn report. Turn 2 (arm t2ic): the model's own turn-1 reply, then the cell's intervention and A again. Rows go
to <run>/evals/LABEL/intcond/results.jsonl (under FBSIM_FREECIV_V3_DATA when set); rerunning resumes. --dry-run prints the call counts and writes
PREFLIGHT_intcond.md (one example conversation per arm) without sending anything. --models defaults to every model
in <run>/run/models_v2.csv. Needs OPENROUTER_API_KEY (credentials/.env)."""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elicit_natcond_v1 import (
    DATA,
    RUN,
    call,
    load_models,
    make_prompt,
    parse_prob,
    spent,
    user_content,
)

SETS = DATA / 'sets' / 'intcond_v1'
lock = threading.Lock()


def build_jobs(limit=0):
    cells = json.load(open(SETS / 'intcond_400.json'))
    turn1 = {q['id']: q for q in json.load(open(SETS / 'intcond_turn1.json'))}
    t1 = []
    for qid in sorted({c['qid'] for c in cells}):
        q = turn1[qid]; pre, tail = make_prompt(q['world'], q['text'], q['criteria'])
        t1.append(dict(item=qid, world=q['world'], prefix=pre, tail=tail))
    if limit: t1 = t1[:limit]
    keep = {j['item'] for j in t1}
    t2 = [dict(item=f"{c['qid']}|{c['arm']}", qid=c['qid'], world=c['world'], cell_id=c['cell_id'], arm_type=c['arm'],
               who=c['who'], followup=c['turn2']) for c in cells if c['qid'] in keep]
    return t1, t2


def preflight(path, t1, t2):
    by = {j['item']: j for j in t1}; lines = [f'# Intcond preflight: {len(t1)} turn-1 and {len(t2)} turn-2 calls per model\n']
    for arm in sorted({j['arm_type'] for j in t2}):
        j = next(x for x in t2 if x['arm_type'] == arm); a = by[j['qid']]
        lines += [f'## {arm} ({j["cell_id"]}, {j["who"]})\n', '### user (turn 1)\n', '```', a['prefix'] + a['tail'], '```',
                  "### assistant\n\n<the model's turn-1 reply>\n", '### user (turn 2)\n', '```', j['followup'], '```\n']
    Path(path).write_text('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--label', default='main'); ap.add_argument('--models', default='')
    ap.add_argument('--models-file', default=str(DATA / 'run' / 'models_v2.csv'))
    ap.add_argument('--workers', type=int, default=0); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--reask', type=int, default=1); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--only-items', help='JSON list of items (turn-1 qids, turn-2 "qid|arm") to send; nothing else is sent')
    a = ap.parse_args()
    if RUN.dir is None: sys.exit('--run BASE (or FBSIM_RUN) is required')
    out = DATA / 'evals' / a.label / 'intcond'
    models = load_models(a.models_file)
    if a.models:
        want = a.models.split(','); models = [m for m in models if m['name'] in want or m['openrouter_id'] in want]
        missing = [w for w in want if not any(m['name'] == w or m['openrouter_id'] == w for m in models)]
        if missing: sys.exit(f'not in models file: {missing}')
    t1, t2 = build_jobs(a.limit)
    print(f'jobs per model: t1ic={len(t1)} t2ic={len(t2)}; {len(models)} models: {[m["name"] for m in models]}', flush=True)
    out.mkdir(parents=True, exist_ok=True); preflight(out / 'PREFLIGHT_intcond.md', t1, t2)
    print(f'example prompts in {out / "PREFLIGHT_intcond.md"}')
    if a.dry_run: return
    import elicit_v2
    from fbsim_core.local import load_env
    load_env(); elicit_v2.KEY = os.environ.get('OPENROUTER_API_KEY')
    if not elicit_v2.KEY: sys.exit('OPENROUTER_API_KEY missing (export it or put it in credentials/.env)')
    ck = out / 'results.jsonl'; done = {}
    if ck.exists():
        for line in open(ck):
            try: r = json.loads(line); done[(r['model'], r['item'], r['arm'])] = r
            except Exception: pass
    f = open(ck, 'a')

    def emit(row):
        with lock:
            f.write(json.dumps(row) + '\n'); f.flush()
        done[(row['model'], row['item'], row['arm'])] = row

    by1 = {j['item']: j for j in t1}
    if a.only_items:   # send only these; turn 2 still builds on the stored turn-1 reply
        only = set(json.load(open(a.only_items)))
        t1 = [j for j in t1 if j['item'] in only]; t2 = [j for j in t2 if j['item'] in only]
        print(f'--only-items: sending at most t1ic={len(t1)} t2ic={len(t2)} per model', flush=True)
    for model in models:
        mid = model['openrouter_id']; t0 = time.time(); W = a.workers or int((model.get('workers') or '').strip() or 16)

        def run(job, arm, msgs, extra):
            key = (mid, job['item'], arm)
            if key in done and done[key].get('value') is not None: return
            row = None
            for attempt in range(1 + a.reask):
                r = call(model, msgs)
                value, pmode = parse_prob(r['text'])
                row = dict(model=mid, item=job['item'], arm=arm, kind='bin', world=job['world'], value=value, parse_mode=pmode,
                           attempts=attempt + 1, ts=time.time(), source='intcond_v1', **extra,
                           **{k: v for k, v in r.items() if k != 'usage_raw'})
                if value is not None or r.get('error'): break
            emit(row)
            print(f"  [{time.strftime('%H:%M:%S')}] {mid} {arm} {job['item']} value={value} mode={pmode} err={row.get('error')}", flush=True)

        def first(j):
            return [{'role': 'user', 'content': user_content(j['prefix'], j['tail'], mid)}]

        with ThreadPoolExecutor(W) as ex:
            list(ex.map(lambda j: run(j, 't1ic', first(j), {}), t1))
        with ThreadPoolExecutor(W) as ex:
            ready = [j for j in t2 if (done.get((mid, j['qid'], 't1ic')) or {}).get('text')]
            list(ex.map(lambda j: run(j, 't2ic', first(by1[j['qid']]) + [
                {'role': 'assistant', 'content': done[(mid, j['qid'], 't1ic')]['text']}, {'role': 'user', 'content': j['followup']}],
                dict(qid=j['qid'], cell_id=j['cell_id'], arm_type=j['arm_type'], who=j['who'],
                     t1_value=done[(mid, j['qid'], 't1ic')].get('value'))), ready))
        rows = [r for (m, _, _), r in done.items() if m == mid]
        print(f"{model['name']} ({mid}): {len(rows)} rows, {sum(r.get('value') is None for r in rows)} unparsed/errors, "
              f"${spent[mid]:.2f} this session, {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(spent), open(out / 'spend_session.json', 'w'), indent=1)
    print('done; rows in', ck)


if __name__ == '__main__':
    main()
