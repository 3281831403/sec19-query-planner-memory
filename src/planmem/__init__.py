"""Query plan cache (current build).

The planner buckets each feature into two ranges and stores the majority plan
per cell.  Four cells are enough while the workload stays in a narrow band; on
the full production feature space the same four cells smear across three very
different plan regions.
"""

from __future__ import annotations

import math

_MAGIC = b"PM0"
_ROWS_MID = 4.5
_SEL_MID = -1.5
_CELLS = 4


def _cell(rows, selectivity):
    log_rows = math.log10(max(float(rows), 1.0))
    log_sel = math.log10(max(float(selectivity), 1e-9))
    row_half = 1 if log_rows >= _ROWS_MID else 0
    sel_half = 1 if log_sel >= _SEL_MID else 0
    return row_half * 2 + sel_half


def fit(samples):
    votes = [dict() for _ in range(_CELLS)]
    for s in samples:
        cell = _cell(s["rows"], s["selectivity"])
        plan = int(s["plan"])
        votes[cell][plan] = votes[cell].get(plan, 0) + 1
    plans = []
    for cell in range(_CELLS):
        if not votes[cell]:
            plans.append(0)
            continue
        best_plan = None
        best_count = -1
        for plan in sorted(votes[cell]):
            count = votes[cell][plan]
            if count > best_count:
                best_count = count
                best_plan = plan
        plans.append(best_plan)
    return {"plans": plans}


def score(model, queries):
    plans = model["plans"]
    return [plans[_cell(q["rows"], q["selectivity"])] for q in queries]


def serialize(model):
    return _MAGIC + bytes(bytearray(int(plan) & 0x03 for plan in model["plans"]))


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("bad plan cache")
    return {"plans": [byte & 0x03 for byte in data[len(_MAGIC):]]}