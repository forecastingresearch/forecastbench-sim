"""Old binary question ids B1-B9, now A17-A25, translated when files written before the rename are read."""

import re

NEW_ID = {f"B{i}": f"A{16 + i}" for i in range(1, 10)}
OLD_ID = {v: k for k, v in NEW_ID.items()}
_OLD_SUFFIX = re.compile(r"_(B[1-9])$")  # question ids end in _<qid>: <scenario>_T<S>_H<h>_<qid>

QID_FIELDS = ("qid", "qid_a", "qid_b")
QUESTION_ID_FIELDS = ("question_id", "question_id_a", "question_id_b", "item")
QID_KEYED_FIELDS = ("counts", "yes_idx")


def qid(q: str) -> str:
    return NEW_ID.get(q, q)


def question_id(s: str) -> str:
    """A question id, or "|"-joined ones (conditional items), with old qids replaced."""
    return "|".join(_OLD_SUFFIX.sub(lambda m: "_" + NEW_ID[m[1]], part) for part in s.split("|"))


def record(r: dict) -> dict:
    """A copy of a stored row (ground truth line, draw cell, prompt job, result) in current ids."""
    out = dict(r)
    for k in QID_FIELDS:
        if isinstance(out.get(k), str):
            out[k] = qid(out[k])
    for k in QUESTION_ID_FIELDS:
        if isinstance(out.get(k), str):
            out[k] = question_id(out[k])
    for k in QID_KEYED_FIELDS:
        if isinstance(out.get(k), dict):
            out[k] = {qid(q): v for q, v in out[k].items()}
    return out


def sort_key(q: str) -> str:
    """The old id: draws sort by it, so a seed draws the same cells as before the rename."""
    return OLD_ID.get(q, q)
