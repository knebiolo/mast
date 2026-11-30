"""Regression tests for time_to_event state timing.

Definition under test, for every row of ``master_state_table``:

* ``time_0`` is the first time the fish was in ``start_state``;
* ``time_1`` is the first time the fish was in ``end_state``;
* the next row starts where this one ended (its ``time_0`` is this ``time_1``).

The release is state 0 and starts at the release time.  A closing ``S -> S`` row,
where present, runs from the first time in the final state to the last detection.

All data are synthetic.  Times are seconds relative to ``BASE``, a real-scale epoch
that sits on a float32 step (float32 resolves only 128 s here).
"""
import numpy as np
import pandas as pd
import pytest

from pymast.formatter import time_to_event

pytestmark = pytest.mark.unit

BASE = 1_900_000_000 - 1_900_000_000 % 128
RELEASE = -100_000
STATES = {"LOW": 4, "HIGH": 5}


class DummyProject:
    def __init__(self, db, tags, output_dir):
        self.db = db
        self.tags = tags
        self.output_dir = output_dir


def _stamp(offset):
    return pd.to_datetime(BASE + offset, unit="s")


def _run(tmp_path, detections, states=STATES, initial_state_release=True, tag_copies=1,
         **data_prep_args):
    """detections: {fish: [(receiver, offset_seconds), ...]}"""
    rows = [
        {"freq_code": fish, "rec_id": rec, "epoch": BASE + offset, "time_stamp": _stamp(offset),
         "lag": 0.0, "overlapping": 0, "ambiguous_overlap": 0.0, "bout_no": 0, "power": 0.0,
         "noise_ratio": 0.0, "det_hist": "0", "hit_ratio": 0.0, "cons_det": 0, "cons_length": 0.0,
         "likelihood_T": 0.0, "likelihood_F": 0.0}
        for fish, dets in detections.items() for rec, offset in dets
    ]
    # make_recaptures_table appends one receiver at a time, so the table is not in time order
    recaptures = pd.DataFrame(rows).sort_values("rec_id", ascending=False, kind="stable")
    db = tmp_path / "tte.h5"
    recaptures.to_hdf(db, key="recaptures", mode="w", format="table", data_columns=True)

    n = len(detections)
    tags = pd.DataFrame(
        {"rel_date": [_stamp(RELEASE)] * n, "rel_loc": ["A"] * n, "cap_loc": ["A"] * n,
         "tag_type": ["study"] * n, "pulse_rate": [1.0] * n, "length": [100] * n, "species": ["TEST"] * n},
        index=pd.Index(list(detections), name="freq_code"))
    tags = pd.concat([tags] * tag_copies)
    project = DummyProject(str(db), tags, str(tmp_path))

    tte = time_to_event(states, project, initial_state_release=initial_state_release)
    tte.data_prep(project, **data_prep_args)
    return tte


def _rows(tte, fish="A"):
    """(start_state, end_state, time_0, time_1) tuples in time order, times relative to BASE."""
    table = tte.master_state_table
    table = table[table.freq_code == fish]
    return sorted(
        ((int(r.start_state), int(r.end_state), r.time_0 - BASE, r.time_1 - BASE) for r in table.itertuples()),
        key=lambda row: (row[2], row[3]))


def _moves(tte, fish="A"):
    return [row for row in _rows(tte, fish) if row[0] != row[1]]


# Several detections per visit, with a HIGH -> LOW change only 10 s wide.
VISITS = {"A": [("LOW", -5000), ("LOW", -4000),
                ("HIGH", -3000), ("HIGH", -2500), ("HIGH", -20), ("HIGH", 40),
                ("LOW", 50), ("LOW", 3000),
                ("HIGH", 9000), ("HIGH", 9500)]}
VISIT_MOVES = [(0, 4, RELEASE, -5000),
               (4, 5, -5000, -3000),
               (5, 4, -3000, 50),
               (4, 5, 50, 9000)]


def test_times_are_exact_to_the_second(tmp_path):
    # one detection per visit, so only timestamp precision is exercised
    tte = _run(tmp_path, {"A": [("LOW", 3), ("HIGH", 10), ("LOW", 301)]})
    assert _moves(tte) == [(0, 4, RELEASE, 3), (4, 5, 3, 10), (5, 4, 10, 301)]


def test_close_detections_do_not_create_a_false_transition(tmp_path):
    tte = _run(tmp_path, VISITS)
    assert [(s, e) for s, e, _, _ in _moves(tte)] == [(s, e) for s, e, _, _ in VISIT_MOVES]


def test_time_0_and_time_1_are_first_times_in_each_state(tmp_path):
    tte = _run(tmp_path, VISITS)
    assert _moves(tte) == VISIT_MOVES


def test_each_row_starts_where_the_previous_row_ended(tmp_path):
    rows = _rows(_run(tmp_path, VISITS))
    for previous, row in zip(rows, rows[1:]):
        assert row[0] == previous[1], f"state chain broken: {previous} then {row}"
        assert row[2] == previous[3], f"time chain broken: {previous} then {row}"


def test_time_delta_is_time_1_minus_time_0(tmp_path):
    table = _run(tmp_path, VISITS).master_state_table
    assert (table.time_delta == table.time_1 - table.time_0).all(), table.to_string()


def test_closing_row_runs_from_final_state_entry_to_last_detection(tmp_path):
    tte = _run(tmp_path, VISITS)
    assert [row for row in _rows(tte) if row[0] == row[1]] == [(5, 5, 9000, 9500)]


@pytest.mark.parametrize("detections", [
    [("LOW", 1000)],
    [("LOW", 100), ("HIGH", 1000)],
], ids=["only detection", "final state seen once"])
def test_closing_row_never_starts_before_the_final_state(tmp_path, detections):
    tte = _run(tmp_path, {"A": detections})
    entered = detections[-1][1]
    for row in _rows(tte):
        if row[0] == row[1]:
            assert row[2] == entered and row[3] == entered, f"closing row {row}, final state entered at {entered}"


def test_fish_sharing_a_release_time_keep_their_own_arrival(tmp_path):
    tte = _run(tmp_path, {
        "A": [("LOW", 100), ("HIGH", 500)],
        "B": [("LOW", 1000), ("LOW", 2000), ("HIGH", 3000)],
    })
    assert _moves(tte, "A") == [(0, 4, RELEASE, 100), (4, 5, 100, 500)]
    assert _moves(tte, "B") == [(0, 4, RELEASE, 1000), (4, 5, 1000, 3000)]


def test_fish_with_one_detection_is_not_dropped(tmp_path):
    tte = _run(tmp_path, {"A": [("LOW", 100)], "B": [("LOW", 1000)], "C": [("LOW", 5000)]})
    for fish, arrival in (("A", 100), ("B", 1000), ("C", 5000)):
        assert _moves(tte, fish) == [(0, 4, RELEASE, arrival)]


def test_receivers_sharing_a_state_are_one_visit(tmp_path):
    states = {"LOW": 4, "HIGH_1": 5, "HIGH_2": 5}
    tte = _run(tmp_path, {"A": [("LOW", 0), ("HIGH_1", 1000), ("HIGH_2", 1200),
                                ("HIGH_1", 1400), ("LOW", 2000)]}, states=states)
    assert _moves(tte) == [(0, 4, RELEASE, 0), (4, 5, 0, 1000), (5, 4, 1000, 2000)]


def test_duplicate_reads_do_not_change_the_result(tmp_path):
    (tmp_path / "once").mkdir()
    (tmp_path / "twice").mkdir()
    once = _run(tmp_path / "once", VISITS)
    twice = _run(tmp_path / "twice", {"A": [det for det in VISITS["A"] for _ in range(2)]})
    assert _rows(once) == _rows(twice)


def test_without_release_state_uses_the_same_definition(tmp_path):
    states = {"LOW": 1, "HIGH": 2}
    tte = _run(tmp_path, VISITS, states=states, initial_state_release=False)
    assert _moves(tte) == [(1, 2, -5000, -3000), (2, 1, -3000, 50), (1, 2, 50, 9000)]


def test_release_row_is_not_counted_and_first_obs_marks_the_first_row(tmp_path):
    table = _run(tmp_path, VISITS).master_state_table
    assert not ((table.start_state == 0) & (table.end_state == 0)).any()
    assert table.presence.tolist() == list(range(len(table)))
    assert table.first_obs.tolist() == [1] + [0] * (len(table) - 1)
    assert table.time_stamp.tolist() == pd.to_datetime(table.time_1, unit="s").tolist()


def test_final_state_seen_once_gets_a_zero_length_diagonal(tmp_path):
    tte = _run(tmp_path, {"A": [("LOW", 100), ("HIGH", 1000)]})
    assert _rows(tte) == [(0, 4, RELEASE, 100), (4, 5, 100, 1000), (5, 5, 1000, 1000)]


def test_detections_before_release_are_ignored(tmp_path):
    tte = _run(tmp_path, {"A": [("HIGH", RELEASE - 500), ("LOW", 100), ("HIGH", 1000)]})
    assert _moves(tte) == [(0, 4, RELEASE, 100), (4, 5, 100, 1000)]


def test_fish_never_moves_back_into_the_release_state(tmp_path):
    states = {"REL": 0, "LOW": 4, "HIGH": 5}
    tte = _run(tmp_path, {"A": [("REL", 10), ("LOW", 100), ("REL", 500), ("HIGH", 1000)]}, states=states)
    assert _moves(tte) == [(0, 4, RELEASE, 100), (4, 5, 100, 1000)]


def test_repeated_tag_records_do_not_repeat_rows(tmp_path):
    tte = _run(tmp_path, VISITS, tag_copies=2)
    assert _moves(tte) == VISIT_MOVES
    assert len(_rows(tte)) == len(VISIT_MOVES) + 1


def _row_by_row(detections, states, initial_state_release):
    """The definition written as the obvious loop, used to check the vectorised code."""
    visits = [(states[rec], offset) for rec, offset in sorted(detections, key=lambda d: d[1])]
    if initial_state_release:
        state, entered = 0, RELEASE
    else:
        starts = [i for i, (s, _) in enumerate(visits) if s == 1]
        if not starts:
            return []
        state, entered = 1, visits[starts[0]][1]
        visits = visits[starts[0] + 1:]
    rows = []
    for i, (new_state, offset) in enumerate(visits):
        last = i == len(visits) - 1
        if new_state != state or last:
            rows.append((state, new_state, entered, offset))
            if last and new_state != state and initial_state_release:
                rows.append((new_state, new_state, offset, offset))
            state, entered = new_state, offset
    return rows


@pytest.mark.parametrize("initial_state_release", [True, False])
def test_matches_the_row_by_row_definition_on_random_histories(tmp_path, initial_state_release):
    states = {"R1": 1, "R2A": 2, "R2B": 2, "R3": 3}
    rng = np.random.default_rng(42)
    detections = {}
    for n in range(300):
        size = int(rng.integers(1, 40))
        offsets = rng.choice(50_000, size=size, replace=False)
        # stick with the previous receiver most of the time so that visits have several detections
        recs = [str(rng.choice(list(states)))]
        for _ in range(size - 1):
            recs.append(recs[-1] if rng.random() < 0.7 else str(rng.choice(list(states))))
        detections[f"F{n:03d}"] = [(rec, int(offset)) for rec, offset in zip(recs, np.sort(offsets))]

    tte = _run(tmp_path, detections, states=states, initial_state_release=initial_state_release)

    got = {}
    for r in tte.master_state_table.itertuples():
        got.setdefault(r.freq_code, []).append((r.start_state, r.end_state, r.time_0 - BASE, r.time_1 - BASE))
    for fish, dets in detections.items():
        assert got.get(fish, []) == _row_by_row(dets, states, initial_state_release), fish


@pytest.mark.xfail(strict=True, reason="adjacency filter drops a mid-record S->S row and loses its entry time")
def test_adjacency_filter_keeps_the_entry_time_of_the_state_the_fish_stayed_in(tmp_path):
    # 2 -> 3 is illegal; once that false visit is removed the fish was in state 2 from 1000 until it reached 4
    states = {"R1": 1, "R2": 2, "R3": 3, "R4": 4}
    tte = _run(tmp_path, {"A": [("R1", 0), ("R2", 1000), ("R2", 1100), ("R3", 2000),
                                ("R2", 2500), ("R4", 4000)]},
               states=states, adjacency_filter=[(2, 3)])
    assert _moves(tte) == [(0, 1, RELEASE, 0), (1, 2, 0, 1000), (2, 4, 1000, 4000)]


def test_summary_durations_match_the_first_arrival_times(tmp_path):
    tte = _run(tmp_path, VISITS)
    tte.summary(print_summary=False)
    table = tte.master_state_table
    moves = table[table.start_state != table.end_state].sort_values("time_0")
    assert moves.dur.tolist() == [t1 - t0 for _, _, t0, t1 in VISIT_MOVES]
