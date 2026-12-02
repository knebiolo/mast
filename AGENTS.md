# PyMAST agent instructions

PyMAST turns raw fish-telemetry detections (radio, acoustic, PIT) into movement and survival tables.
It is a Python package in `pymast/`. The user is a biologist who writes some code, not a software
engineer. Explain in plain language, make small changes, and ask when unsure. Do not guess.

## Setup and commands

Use the Python environment the user already activated. Install once with `pip install -e ".[dev]"`.

| Task | Command |
| --- | --- |
| All tests (about 10 seconds) | `python -m pytest -q` |
| Quick smoke tests | `python -m pytest -m smoke -q` |
| One test file | `python -m pytest tests/test_tte_state_timing.py -q` |
| Syntax-error check | `python -m flake8 pymast tests --count --select=E9,F63,F7,F82` |

Some tests skip on purpose (no GUI library, or they need local data). That is fine; say how many skipped.
Use the file tools to read and search. Avoid shell commands that only work on one operating system.

## What is where

| Path | Purpose |
| --- | --- |
| `pymast/radio_project.py` | project object, HDF5 database, import, classification, recaptures table |
| `pymast/parsers.py` | one reader per receiver type; timestamp and file-format edge cases |
| `pymast/naive_bayes.py`, `predictors.py` | false-positive classifier |
| `pymast/overlap_removal.py` | bouts and overlap between receivers |
| `pymast/formatter.py` | tables for models: `time_to_event`, `cjs_data_prep`, `lrdr_data_prep` |
| `tests/` | pytest tests (mark names are in `pytest.ini`) |
| `README.md`, `GETTING_STARTED.md`, `ARCHITECTURE.md`, `docs/` | documentation |
| `CHANGELOG.md` | record every user-visible change under `[Unreleased]` |

The big files are 1,000 to 3,000 lines. Never read a whole one. Search for the function name, then read
about 80 lines around it. Skip `.spyproject/`, `.pylint.d/`, `.ipynb_checkpoints/`, `.virtual_documents/`,
`build/`, `dist/`, `*.ipynb`, `*.zip`, and `.ai_journal/` unless asked.

## How to work

1. Say what you plan to change and why, in two or three sentences, before you edit anything.
2. Change one thing at a time. Prefer a small edit over a rewrite. No renaming, reformatting or tidying that
   was not asked for.
3. Find the closest test and run it first. Then run `python -m pytest -q`.
4. Add or update a test for every behavior change. A bug fix needs a test that fails without the fix.
5. If a test fails, show the real output. Do not edit a test to make it pass unless the test itself is wrong,
   and then say so.
6. Keep public method names, arguments and output columns the same unless the user approves a change.
7. Fail loudly. Raise a clear error instead of hiding a problem with `try/except: pass` or a silent default.
8. When behavior changes, check that `README.md`, `GETTING_STARTED.md`, `ARCHITECTURE.md` and `docs/` still
   match the code, and fix them or say what no longer matches.
9. End each task by reporting: what you changed (file names), tests passed, skipped and failed, and what you
   did not verify.

## Safety rules

- Work on a git branch, never on `master`. Do not commit, push, merge or delete branches unless the user asks.
- Never run the pipeline on the user's original project folder or `.h5` file. Work on a copy. The pipeline
  rewrites the database, tag tables and CSV files in place.
- Never edit, move or delete `*.h5`, `tblMaster*.csv`, raw data, or anything under `docs/client/`.
- This repository is public. Never put real study names, client or person names, tag IDs, drive or folder
  paths, or email addresses in code, tests, docs, the changelog or `.ai_journal/`. Use made-up IDs in tests.
- Do not add dependencies without asking.
- Do not run commands that delete or overwrite files or rewrite git history.

## Facts to get right

- **`time_to_event` timing.** `time_0` is the first time the fish was in `start_state` (for state 0, the
  release time). `time_1` is the first time in `end_state`. The next row's `time_0` equals this row's
  `time_1`. With `initial_state_release=True` a fish with detections also has one final row from its last
  state back to itself, as its closing record. Tests: `tests/test_tte_state_timing.py`.
- **Epoch seconds** are about 1.7 billion. Keep them `float64` or `int64`. `float32` rounds them to
  128-second steps and silently corrupts durations.
- **Detections at the same second** are ordered by their full timestamp.
- **PIT receivers** have no signal power; classification passes every read of a registered tag through.
- **Database layout** (HDF5): `/raw_data`, `/classified`, `/presence`, `/overlapping`, `/recaptures`,
  `/project_setup/tags`, `/project_setup/receivers`, `/project_setup/nodes`. Keep these tables compatible
  when appending.
- **Pipeline order:** import, classify, bouts, overlap removal, recaptures table, then format for a model.
- **pandas:** the code must work on pandas 2.x and 3.x. Parse mixed date strings with `format="mixed"`.
- **Known open issues** (do not fix unless asked): the adjacency filter in `time_to_event` can lose a
  state's entry time (an expected-failure test covers it); `PIT_Multiple` in `parsers.py` computes wrong
  epochs under pandas 3; the PIT path fills unmatched `bout_no` with 0.

## Session notes

For meaningful work, add a short note to `.ai_journal/session/YYYY-MM-DD-topic.md`: date, files touched,
why, tests run, open risks, next steps. Follow the privacy rule above. The long-form project rules are in
`.ai_journal/system.prompt.txt`; read them only if asked.
