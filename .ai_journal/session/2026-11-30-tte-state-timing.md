# time_to_event state timing restored (UTC 2026-11-30)

Branch: fix/tte-state-timing.

## Cause
- Aug 2024 vectorisation (88a9c73) made time_0 the previous detection instead of first time in start_state.
- Feb 2025 drop_duplicates without freq_code dropped rows and fish.
- float32 epoch rounded times to 128 s.

## Definition (confirmed by lead scientist)
time_0 = first time in start_state; time_1 = first time in end_state; next row's time_0 = this row's time_1.

## Files touched
pymast/formatter.py (new _build_state_table; four repair helpers removed; PR #33 changes applied),
tests/test_tte_state_timing.py, tests/test_tte_project_data.py, tests/test_formatter_tte.py (PR #33), CHANGELOG.md.

## Validation
- 108 passed, 7 skipped, 1 xfail on pandas 3.0.6 and 2.3.3, including the project data check (client .h5, read only).
- Matches the pre-rewrite loop on the project database apart from: no 0->0 rows for never-detected tags,
  added zero-length closing rows, and one same-second tie now ordered by time_stamp.
- Skipped: GUI tests (no PySide6), tests needing other local data.

## Open
- Adjacency filter loses entry time when it drops a mid-record S->S row (xfail test); also leaves time_delta stale.
- Rev2 outputs built beside the earlier ones in the git-ignored client folder, with a rebuild script;
  checked against an independent rebuild from raw receiver files, identical on pandas 2.3.3 and 3.0.6.
- Earlier time_to_event results from other analyses still need review.
- PIT_Multiple epoch bug, PIT bout_no fill, PIT_Multiple skiprows and CI Python 3.9 findings still open.
