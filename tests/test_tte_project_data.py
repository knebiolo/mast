"""Check time_to_event against an independent calculation on a real project database.

Set ``PYMAST_TEST_TTE_DB`` to a project ``.h5`` file whose receivers table has one or
more ``*_state`` columns.  The database is only read.  Skipped when the variable is unset.

The expected transitions are rebuilt here from ``/recaptures``: sort each fish by
integer epoch, collapse consecutive detections in the same state into one visit, and
take the first time of each visit.  Release (state 0) is the first visit.
"""
import contextlib
import io
import os

import pandas as pd
import pytest

from pymast.formatter import time_to_event

pytestmark = pytest.mark.integration

COLUMNS = ["freq_code", "start_state", "end_state", "time_0", "time_1"]


class DummyProject:
    def __init__(self, db, tags):
        self.db = db
        self.tags = tags


def _expected_moves(recaptures, states, release_epoch):
    data = recaptures[recaptures.rec_id.isin(list(states))
                      & (recaptures.overlapping == 0) & (recaptures.ambiguous_overlap == 0)
                      & recaptures.freq_code.isin(release_epoch.index)]
    data = data.assign(state=data.rec_id.map(states).astype(int))
    data = data.sort_values(["freq_code", "epoch"])

    # a fish heard in two states in the same second has no defined order
    clash = data.groupby(["freq_code", "epoch"]).state.nunique()
    ambiguous = set(clash[clash > 1].index.get_level_values("freq_code"))
    data = data[~data.freq_code.isin(ambiguous)]

    visits = data[data.state != data.groupby("freq_code").state.shift()]
    previous = visits.groupby("freq_code")[["state", "epoch"]].shift()
    moves = pd.DataFrame({
        "freq_code": visits.freq_code,
        "start_state": previous.state.fillna(0),
        "end_state": visits.state,
        "time_0": previous.epoch.fillna(visits.freq_code.map(release_epoch)),
        "time_1": visits.epoch,
    })
    return moves, ambiguous


def _as_set(moves):
    return {(str(r.freq_code), int(r.start_state), int(r.end_state), int(r.time_0), int(r.time_1))
            for r in moves[COLUMNS].itertuples(index=False)}


def test_project_transitions_match_independent_calculation():
    db = os.environ.get("PYMAST_TEST_TTE_DB")
    if not db:
        pytest.skip("Set PYMAST_TEST_TTE_DB to run the time-to-event project data test.")
    assert os.path.isfile(db), f"PYMAST_TEST_TTE_DB does not exist: {db}"

    recaptures = pd.read_hdf(db, "recaptures")
    receivers = pd.read_hdf(db, "project_setup/receivers")
    tags = pd.read_hdf(db, "project_setup/tags")
    tags["rel_date"] = pd.to_datetime(tags.rel_date, format="mixed")
    release_epoch = (tags.rel_date - pd.Timestamp(0)) // pd.Timedelta("1s")

    state_columns = [c for c in receivers.columns if c.endswith("_state")]
    assert state_columns, "The receivers table has no *_state column."

    failures = []
    for column in state_columns:
        states = {str(rec): int(state) for rec, state in receivers[column].dropna().items()}
        expected, ambiguous = _expected_moves(recaptures, states, release_epoch)

        project = DummyProject(db, tags.copy())
        with contextlib.redirect_stdout(io.StringIO()):
            tte = time_to_event(states, project, initial_state_release=True)
            tte.data_prep(project)
        table = tte.master_state_table
        table = table[(table.start_state != table.end_state) & ~table.freq_code.isin(ambiguous)]

        want, got = _as_set(expected), _as_set(table)
        if want != got:
            path_want = {row[:3] + (row[4],) for row in want}
            path_got = {row[:3] + (row[4],) for row in got}
            failures.append(
                f"{column}: expected {len(want)} transitions from {expected.freq_code.nunique()} fish, "
                f"got {len(got)} from {table.freq_code.nunique()} fish; "
                f"{len(want & got)} exact, {len(want - got)} expected rows missing or wrong, "
                f"{len(got - want)} rows not expected; "
                f"matching on states and arrival second only: {len(path_want & path_got)}; "
                f"{len(ambiguous)} fish skipped for same-second ties")

    assert not failures, "\n" + "\n".join(failures)
