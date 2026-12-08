"""Shape-to-plan lookup table for the query planner.

The pilot build split the (log-rows, log-selectivity) feature space into four
halves and stored one majority plan per cell.  That covered two narrow report
families; once the real-time dashboards spread queries across three orders of
magnitude in rows and two in selectivity, the same four cells smeared over
three distinct plan regions and accuracy fell to 0.69-0.81.

The replacement is a fine uniform grid over the log-log feature space.  Each
cell holds a 2-bit plan id (the planner only has three join plans), so 240
cells pack into 60 bytes plus a 3-byte header: 63 bytes total, inside the
64-byte budget.  Cell plans are learned purely from the observed sample
labels, which keeps the table valid when peak/off-peak cost weights shift the
true decision boundaries -- the labels move with the costs, no hard-coded
thresholds.  Empty cells (sparse workloads, cold cache) inherit the majority
plan of their nearest populated cells rather than a single global default.
"""

from __future__ import annotations

import math

_MAGIC = b"PM1"
_N_ROW_BINS = 4
_N_SEL_BINS = 240 // _N_ROW_BINS  # 60 selectivity bins per row band
_N_CELLS = _N_ROW_BINS * _N_SEL_BINS

# Log10 feature domain with a margin around the production ranges
# (rows span 1e3..1e6, selectivity spans ~3e-3..1).  Queries outside the
# domain are clamped to the border cells.
_LOG_ROWS_LO, _LOG_ROWS_HI = 2.5, 6.5
_LOG_SEL_LO, _LOG_SEL_HI = -3.2, 0.2


def _log10(value):
    return math.log10(max(float(value), 1e-12))


def _cell(rows, selectivity):
    log_rows = min(max(_log10(rows), _LOG_ROWS_LO), _LOG_ROWS_HI)
    log_sel = min(max(_log10(selectivity), _LOG_SEL_LO), _LOG_SEL_HI)
    row_bin = int((log_rows - _LOG_ROWS_LO) / (_LOG_ROWS_HI - _LOG_ROWS_LO) * _N_ROW_BINS)
    sel_bin = int((log_sel - _LOG_SEL_LO) / (_LOG_SEL_HI - _LOG_SEL_LO) * _N_SEL_BINS)
    row_bin = min(row_bin, _N_ROW_BINS - 1)
    sel_bin = min(sel_bin, _N_SEL_BINS - 1)
    return row_bin * _N_SEL_BINS + sel_bin


def fit(samples):
    votes = [dict() for _ in range(_N_CELLS)]
    global_votes = {}
    for s in samples:
        cell = _cell(s["rows"], s["selectivity"])
        plan = int(s["plan"]) & 0x03
        votes[cell][plan] = votes[cell].get(plan, 0) + 1
        global_votes[plan] = global_votes.get(plan, 0) + 1

    # Global majority plan as the last-resort default for an empty cache.
    if global_votes:
        default_plan = max(sorted(global_votes), key=lambda p: global_votes[p])
    else:
        default_plan = 1

    plans = [0] * _N_CELLS
    populated = [False] * _N_CELLS
    for cell in range(_N_CELLS):
        if votes[cell]:
            populated[cell] = True
            plans[cell] = max(sorted(votes[cell]), key=lambda p: votes[cell][p])

    # Empty cells take the majority plan of the nearest populated cells,
    # expanding Chebyshev ring by ring so the fill follows local structure.
    for cell in range(_N_CELLS):
        if populated[cell]:
            continue
        row_bin, sel_bin = divmod(cell, _N_SEL_BINS)
        fill_plan = None
        for ring in range(1, max(_N_ROW_BINS, _N_SEL_BINS) + 1):
            ring_votes = {}
            row_lo = max(0, row_bin - ring)
            row_hi = min(_N_ROW_BINS - 1, row_bin + ring)
            sel_lo = max(0, sel_bin - ring)
            sel_hi = min(_N_SEL_BINS - 1, sel_bin + ring)
            for rb in range(row_lo, row_hi + 1):
                for sb in range(sel_lo, sel_hi + 1):
                    # Only the ring border matters; inner cells were checked
                    # in earlier iterations and are either populated sources
                    # or still-empty holes.
                    if (
                        abs(rb - row_bin) != ring
                        and abs(sb - sel_bin) != ring
                    ):
                        continue
                    neighbor = rb * _N_SEL_BINS + sb
                    if populated[neighbor]:
                        for plan, count in votes[neighbor].items():
                            ring_votes[plan] = ring_votes.get(plan, 0) + count
            if ring_votes:
                fill_plan = max(sorted(ring_votes), key=lambda p: ring_votes[p])
                break
        plans[cell] = default_plan if fill_plan is None else fill_plan

    return {"plans": plans}


def score(model, queries):
    plans = model["plans"]
    return [int(plans[_cell(q["rows"], q["selectivity"])]) for q in queries]


def serialize(model):
    # Four 2-bit plan ids per byte, low bits first.
    packed = bytearray((_N_CELLS * 2 + 7) // 8)
    for index, plan in enumerate(model["plans"]):
        packed[index >> 2] |= (int(plan) & 0x03) << ((index & 3) * 2)
    return _MAGIC + bytes(packed)


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("bad plan cache")
    payload = data[len(_MAGIC):]
    plans = []
    for index in range(_N_CELLS):
        byte = payload[index >> 2]
        plans.append((byte >> ((index & 3) * 2)) & 0x03)
    return {"plans": plans}
