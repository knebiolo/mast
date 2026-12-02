# Changelog

All notable changes to PyMAST (Movement Analysis Software for Telemetry) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **`time_to_event` measured movements from the wrong time.** Since August 2024 `time_0` was the previous *detection*, not the first time
  the fish was in `start_state`, so durations were too short whenever a visit had more than one detection. `time_0` is the first time in
  `start_state`, `time_1` the first time in `end_state`, and each row starts where the previous one ended. **Results produced with earlier
  versions should be redone.**
- **`time_to_event` dropped rows and whole fish.** Rows of different fish with the same `time_0` and states (for example fish released on
  the same day) were removed as duplicates.
- **`time_to_event` with `initial_state_release=True`** now ignores detections dated before the release, takes one release record per fish
  when the tag table has several, and sets `first_obs` to 1 on each fish's first row (it was always 0).
- **`time_to_event` timed everything in 128 second steps.** It cast epoch seconds (about 1.5 billion) to float32, which cannot resolve better than
  128 s at that size, so every `time_delta`, `time_0` and `time_1` was a multiple of 128 s and many short intervals came out as zero length (169 of
  1,141 in one 2019 season). Epoch and lag are now float64 and the summary uses 64-bit integers; durations are exact to the second.
- **`time_to_event` failed on a tag table without `length`, `rel_loc` or `cap_loc`.** Those columns are now optional. Asking to filter on
  `rel_loc` or `cap_loc` when the tag table lacks the column raises a clear error instead of a `KeyError`.

### Added
- `AGENTS.md`, `opencode.jsonc` (permissions that keep data files and git history safe), `.opencode/command/` slash commands and
  `docs/AGENT_GUIDE.md` for working on PyMAST with an AI coding assistant such as OpenCode.

### Changed
- `ARCHITECTURE.md` now lists the real import method (`telem_data_import`), no longer mentions a bout-size filter that `time_to_event` does
  not apply, and describes `time_0` and `time_1` as first times in a state.

### Planned
- R package wrapper

---

## [1.2.2] - 2026-10-16

### Fixed
- **`bout` still needed gigabytes after several classification rounds.** The 1.2.1 change read only the `iter` column to find the last
  round, but pandas reads whole rows from the file even when one column is requested (3.0 GB for a 5.4-million-row receiver; about 27 GB
  for 48 million). The last round is now found from row coordinates plus the single `iter` column (0.36 GB, 2.5 times faster); `bout` on that
  receiver peaks at 1.0 GB. The bouts are identical.

---

## [1.2.1] - 2026-10-16

### Fixed
- **`bout` used tens of gigabytes after several classification rounds.** It read every round of every column for the receiver and then kept
  the last round. The last round is now found from the `iter` column alone and only the needed columns of that round are read; the bouts
  are identical (checked on 1.5 million real detections). `classify_until_stable` makes multi-round tables normal, so this mattered.

Note: `v1.2.0` and `v1.2.1` were tagged on GitHub but never published to PyPI; 1.2.2 is the first PyPI release of the 1.2 changes.

---

## [1.2.0] - 2026-10-16

### Added
- `bout(..., min_detections=1)`: drop bouts with fewer detections than this after clustering. The default keeps
  every bout (unchanged behaviour); a value such as the project's `detection_count` requires a sustained presence.
  It is applied after clustering because DBSCAN's `min_samples` cannot express this for receivers that scan several
  frequencies (a Lotek SRX800 hears a tag at most about three times in a 15 s window).

### Fixed
- **pandas 3**: positional access on label-indexed Series (`row[1][0]`, `next_row[0]`) in the SRX600/SRX800/SRX1200
  header parsers raised `KeyError: 0`; replaced with `.iloc[0]`. `train()` tested the receiver index with
  `dtype != 'object'`, which is true for pandas 3's string dtype, so string receiver ids were treated as numeric.
- **HDF5 1.14**: `initialize_hdf5` kept an h5py handle open while pandas wrote the setup tables to the same file
  (lock error, then "truncated file"). The groups are now created and the file closed before pandas writes.
- **SRX800/SRX600 importers** accept `ant_to_rec_dict=None` (every antenna belongs to `rec_id`), as `orion_import`
  already did; previously `TypeError: 'NoneType' object is not iterable`.
- **`epoch` dtype**: the SRX800/SRX600 importers cast `epoch` to `float32` (about two minutes of resolution at current
  epoch values) while every other importer stores `int64`; appending to a project that already held Orion data failed
  with "Cannot serialize the column [epoch]". Now `int64`.
- **SRX800/SRX600** raise a clear `ValueError` when the `** Data Segment **` marker is missing (for example a
  "Code_log data" listing) instead of `UnboundLocalError: dataRow`.
- **`orion_import`** with `ant_to_rec_dict` filtered `Ant == 1` for every antenna instead of the loop variable.
- **`make_recaptures_table`** read the whole `classified`, `presence` and `overlapping` tables once per receiver; it now
  filters while reading (about 10x faster on a 20-million-row project). It also left-merged bouts and filled missing
  bout numbers with 0, but bout numbers start at 0, so detections without a bout were attached to a real bout; it now
  keeps only detections that belong to a bout.

### Changed
- `bout._detect_bouts` builds the presence table with DataFrames instead of one Python dict per detection (iterrows
  over millions of detections was the bottleneck); output columns and values are unchanged.

### Added (1.2 performance and correctness work)
- `radio_project.classify_receiver`, `classification_tables`: classify every tag at a receiver in one read and one write, with the
  likelihood tables built once per round. `classify()` is now a thin wrapper.
- `radio_project.train_receiver`: training predictors for every tag at a receiver in one read and one write; `train()` is a wrapper.
- `radio_project.classify_until_stable`: the non-interactive form of `reclassify`. Repeats classification until, for every receiver, fewer
  than `flip_tol` of detections change class and the number called true moves by less than `count_tol` (or `max_iter` rounds, with a warning
  naming receivers still changing). Rounds and per-receiver progress are stored in the project database, so an interrupted run resumes.
- `radio_project.expected_false_share`: estimates how many detections called true are noise, from valid-but-undeployed codes, per receiver and
  round. Self-training can keep shedding real detections round after round, so "nothing changes" is not a safe stopping rule on its own.
- `naive_bayes.LikelihoodTable`; `predictors.max_contiguous_runs`; `create_training_data(columns=...)`.

### Fixed (1.2)
- **Overlap reduction mixed up detections that share a row label.** Detections reach the overlap step with non-unique row labels (every import
  file and every classified tag is appended with its own 0..n index; on a real 2016 project 79 to 93 percent of the rows at two receivers
  shared a label). Rows were looked up by label, so a bout's posterior statistics came from other tags' rows and every row sharing a flagged
  label was marked overlapping: a tag that never overlapped anything was removed along with the one that did. Labels are now reset to positions.
  **Results of earlier `overlap_reduction` runs on such projects should be redone.** On the 2016 project the share of tailrace bout detections
  removed fell from 81 and 90 percent to 50 and 72 percent at the two largest receivers (this comparison also includes the small
  classification change below).
- **Naive Bayes lookups silently missed.** Training values are stored as float32 and the observed values are computed as float64, and a value such
  as 1/11 is not equal in the two types, so most `hit_ratio` observations missed the lookup table and received the default likelihood (35 percent
  found for one fish). Observations are now cast to the training dtype. `legacy=True` (on `classification_tables`, `classify_receiver`,
  `classify`, `classify_until_stable`) reproduces the old lookups exactly. On the 2016 project the effect on the final kept detections is small
  (0.2 percent), the main difference is faster convergence.
- **`epoch` was computed as `astype('int64') // 10**9`**, which is only right for nanosecond datetimes. pandas 3 parses date strings to
  microsecond or second resolution, so Orion, ARES, VR2 and SRX1200 epochs came out 1000 or 10**9 times too small (breaking lag, hit ratio and
  noise ratio). A single helper now gives whole seconds at any resolution.
- `classify()` ignored `threshold_ratio` (always 1.0). It is now honoured; the default is unchanged.
- Clear errors for an empty or single-class training set, missing predictor columns and unknown receivers (a bare `ZeroDivisionError` before).

### Added (importers)
- `parsers.lotek_codelog` and `parsers.srx800_legacy`: import the Lotek "Code_log data" text dumps (SRX600 and similar) and the older SRX800
  text export (columns DATE TIME CHA PWR ANT CODE), both with Excel day numbers for dates. Channels are converted to frequencies with the
  file's own `Active scan_table`, or with `scan_table=` for a dump fragment that has none; a channel that maps to two frequencies is an error.
  Damaged lines (memory-dump damage, a record cut off at the end of a file) are skipped, logged and kept in the `/import_damaged_lines`
  table; if more than 5 percent of a file (and more than 10 lines) is damaged a `ValueError` is raised.
- `parsers.detect_lotek_layout`; `telem_data_import(layout='auto')` uses it for `srx600`/`srx800` receivers and falls back to the usual
  parser for files it does not recognise, so existing imports are unchanged.
- `telem_data_import(file_pattern=...)` keeps companion files (.hex, .cfg, .csv) out; files are now imported in sorted order and
  sub-folders are skipped.
- Overlapping downloads repeat detections. `telem_data_import` now always warns how many detections repeat an earlier one (same tag, second
  and power); `deduplicate=True` removes them (first copy kept). Off by default, so results are unchanged.
- Checked on 100 real files (SRX600 dumps and legacy SRX800 exports, four seasons): detection and damaged-line counts equal an independent
  line-by-line parse in all 93 files that carry their own channel table; the other 7 are headerless fragments that need `scan_table=`.

### Fixed (packaging and CI)
- **Python 3.9**: `pip install pymast` resolved numpy 2.0.2, but PyTables 3.9.x is built against numpy 1.x, so `import tables` failed with
  "numpy.dtype size changed". numpy is now capped below 2 on Python 3.9 (`pyproject.toml`, `requirements.txt`); 3.10 and later are unchanged.
- **CI had been red since September** at the first flake8 step, so the test suite never ran there. Two causes: `test_ares_parser_basic` had
  lost its decorator and `def` line in an old refactor (its body was unreachable code), and `scripts/07_time_to_event_model.py` called an
  undefined name. Both fixed; the ARES parser test runs again. CI now passes on Python 3.9, 3.10 and 3.11.

### Changed (1.2)
- Speed, with output verified identical to the previous code on real data (2016 project, 5.3 million detections): classification of a
  whole receiver set 31 times faster (7.2 min to 14 s per round), training 53 times faster (12.9 min to 15 s), bouts vectorised (identical
  bouts on 1.5 million detections), overlap reduction for one receiver pair from 18 min to under 30 s. A repeat-classification round on a
  17-million-detection season went from hours (swap-bound) to about 2.5 minutes.
- `bout`: gaps larger than eps start a new bout, in one vectorised pass (exactly what DBSCAN with `min_samples=1` returns in one dimension).
  The "Detected N bouts" message now counts bouts per tag.
- `predictors.detection_history` is vectorised (no per-row string join or tile copies); identical output.

---

## [1.1.2] - 2026-09-23

### Fixed
- **Home page workflow tile labels were clipped/unreadable**: multi-word step
  button labels (e.g. "Import Data", "Time-to-Event Model") overflowed the
  tile width since `QPushButton` does not word-wrap its text. Each word now
  renders on its own line.
- **Setup tile label wasn't bold**: it previously used a lighter font weight
  (600) than the other workflow tiles (700); now matches with a bold weight.

---

## [1.1.1] - 2026-09-23

### Fixed
- **GUI fails to launch for standard `pip install` users**: `_find_repo_root()`
  assumed the package always lives at `<repo>/pymast/` (true for a git clone
  or editable install), but a standard (non-editable) `pip install` copies the
  package into `site-packages/pymast`, causing logs and file-dialog defaults
  to incorrectly resolve to the `site-packages` directory itself. Writing to
  that location can raise a `PermissionError` before the GUI window even
  appears, depending on where Python is installed. Now falls back to the
  current working directory (typically wherever `RUN_PYMAST_GUI.bat` lives)
  or the user's home directory.

---

## [1.1.0] - 2026-09-22

### Added
- **GUI Launcher (RUN_PYMAST_GUI.bat)**: Robust Windows batch launcher with multi-method fallback
  - Attempts 4 launch methods in order: system python (pip users) → custom conda env → conda registry → Anaconda default path
  - Automatically detects and uses custom conda environment at `C:\Users\Kevin.Nebiolo\Desktop\conda_envs\pymast`
  - Works seamlessly with both pip install and conda install users
  - Clear installation/troubleshooting guidance on launch failure
  - No manual repo path configuration needed
- **Interactive UI (`pymast.gui_launcher`)**: PySide6 desktop GUI covering the full workflow
  (project setup, import, classification, bouts, overlap resolution, recaptures, CJS/TTE
  export), with session save/restore and an in-app data viewer.

### Fixed
- **Silent PIT import failures**: `parsers.PIT()` now raises a descriptive `ValueError`
  instead of silently returning zero rows when a multi-antenna `ant_to_rec_dict` doesn't
  match any rows for the target receiver.
- **Swallowed GUI validation errors**: GUI actions that parse/validate input before
  dispatching to a background thread (Import, Bouts, Overlap, Recaptures, TTE, CJS) now
  surface errors via a dialog and the GUI log instead of only writing to `logs/gui_crash.log`.
- **Row-duplication in Time-to-Event models**: `formatter.time_to_event` now de-duplicates
  `project.tags` (keeping the most recent release record per `freq_code`) before merging
  against recaptures data. Master tag tables containing multiple capture/release rows for
  the same physical tag (e.g. recaptured fish) were previously causing every detection row
  for those fish to be duplicated, inflating downstream transition/duration counts.
- **GUI hang in `make_recaptures_table`**: removed a blocking `input()`-based confirmation
  prompt in the PIT-study recaptures path. It had no way to be answered from a GUI
  background thread and would hang indefinitely with no error surfaced; it also aborted
  processing of all remaining receivers if answered "no" instead of skipping just one.

---

## [1.0.6] - 2026-02-05

### Improved
- **Better Error Handling**: Added helpful error message when dask import fails in `make_recaptures_table()`
  - Provides clear guidance on fixing broken dask installations
  - Recommends uninstalling dask-ml if present
  - Suggests reinstalling dask with --force-reinstall
  - Prevents cryptic error messages when dask has version conflicts

---

## [1.0.5] - 2026-02-05

### Fixed
- **Critical Import Fix**: Resolved `InvalidVersion` error when dask package has malformed version string
  - Moved all `dask` module imports from module-level to function-level (lazy loading)
  - Prevents import failures when `dask.__version__ = 'unknown'` or when dask/dask-ml have version conflicts
  - Affected modules: `pymast.overlap_removal`, `pymast.radio_project`
  - Package now imports successfully even with broken dask installations
  - Dask is only imported when `make_recaptures_table()` is called

### Technical Details
- Root cause: Some Anaconda environments have dask packages with `__version__ = 'unknown'`
- When `dask-ml` was present (from v1.0.3 or earlier), it would fail parsing dask version during module import
- Solution: Deferred all dask imports until runtime when specific functions need them
- Backward compatible: All existing code continues to work unchanged

---

## [1.0.4] - 2026-02-04

### Fixed
- Removed hard runtime import failures on systems without `dask-ml`.
- Removed `dask-ml` from package dependency manifests (`pyproject.toml`, `requirements.txt`, `environment.yml`).
- Updated installation smoke tests to validate `scikit-learn` availability instead of `dask-ml`.
- Updated docs to reflect that `dask-ml` is no longer required for installation.

---

## [1.0.3] - 2026-02-03

### Fixed
- **Critical Installation Fix**: Ensured `dask-ml` dependency is always installed when using `pip install pymast`
  - Raised minimum Python version from 3.8 to 3.9 (required for modern dask-ml compatibility)
  - Updated `dask-ml` version constraint to `>=2022.1.22` for better stability
  - Removed silent fallback that masked missing dask-ml installation
  - Added clear error messages when dask-ml is missing, guiding users to correct Python version
  - Updated Python classifiers in `pyproject.toml` to reflect 3.9-3.12 support

### Added
- **Installation smoke test**: `tests/test_installation_smoke.py` verifies all critical dependencies install correctly
- **Improved documentation**: Added Spyder/Anaconda installation guidance to README
  - Recommend `python -m pip install pymast` to ensure correct environment
  - Added Python version requirement (3.9+) prominently in README

### Changed
- Updated badge in README from Python 3.8+ to Python 3.9+
- Synchronized `requirements.txt` with `pyproject.toml` dependencies

---

## [1.0.2] - 2026-02-02

### Added
- **Import Statistics**: `telem_data_import()` now displays comprehensive statistics after import:
  - Total detection count
  - Mean detections per file
  - Unique tag count
  - Tag table validation: checks for duplicate freq_codes in the master tags table (configuration error)
  - Orphan tags check: identifies tags detected but not defined in the tags table
  - Time coverage: start/end dates, duration, and detection rate per hour
- Statistics are formatted for readability and printed to console (visible without logging configuration)
- Both print() and logger output for maximum visibility
- Graceful error handling if statistics cannot be calculated

---

## [1.0.1] - 2026-01-28

### Fixed
- PIT parser: allow fixed-width Biomark exports to map receivers via `Reader ID` when `ant_to_rec_dict` is provided.
- PIT parser: clearer error message when no antenna/reader column is found in fixed-width files.

---

## [1.0.0] - 2025-11-24

**First Official Public Release** - Implementing peer-reviewed algorithms from Nebiolo & Castro-Santos (2024)

### Added

#### Documentation & Usability
- **Comprehensive Documentation**: All modules now have Google/NumPy style docstrings
  - `parsers.py`: Complete documentation for all 8 parser functions
  - `predictors.py`: Documentation for all predictor functions
  - `naive_bayes.py`: Full module and function documentation
  - `radio_project.py`: Enhanced module overview with HDF5 structure
  - `overlap_removal.py`: Detailed bout detection and overlap resolution docs
  - `fish_history.py`: Enhanced class documentation
  - All modules accessible via Python `help()` system
- **User Guides**:
  - `GETTING_STARTED.md`: Complete beginner's guide with 5-step workflow
  - `GITHUB_DESKTOP_GUIDE.md`: Step-by-step merge instructions
  - `PUBLICATIONS.md`: Track academic papers using PyMAST
  - `RELEASE_CHECKLIST.md`: Standardized release process
  - `RELEASE_NOTES_v1.0.0.md`: Comprehensive release documentation
- **Testing Framework**:
  - Automated test suite with pytest
  - `autotest.py`: One-click testing for non-developers
  - CI/CD pipeline with GitHub Actions
  - Test coverage reporting

#### Features
- **Visualization Enhancements**:
  - Bout length visualization with 4-panel analysis
  - Comprehensive 8-panel overlap analysis (network, temporal, power, etc.)
  - Posterior ratio analysis for overlap quality assessment
- **Bout Spatial Filter**: Automatically identifies temporally overlapping bouts across receivers
- **Enhanced HDF5 Storage**: Conditionally includes power and posterior columns in overlapping table
- **Logging Support**: Comprehensive logging throughout codebase
- **Input Validation**: Enhanced error handling and data validation

### Changed
- **README.md**: 
  - Streamlined with clear navigation to documentation
  - Added peer-reviewed publication citation prominently
  - Updated badges and installation instructions
- **Adjacency Filter**: Fixed bugs and added summary statistics output
- **Overlap Resolution**: Moved bout spatial filter to correct module (overlap_removal.py)
- **Python Version**: Updated minimum requirement from 3.5 to 3.8
- **Dependencies**: Modernized to current stable versions (numpy≥1.20, pandas≥1.3, etc.)
- **Package Name**: Standardized as 'pymast' across all platforms
- **Database Backend**: Migrated from SQLite to HDF5 for performance

### Fixed
- **Adjacency Filter Bugs**:
  - Fixed assignment operator (== vs =) causing silent failure
  - Fixed tuple vs list bug in carryforward logic
  - Reduced excessive print statement spam
  - Added summary statistics (transitions removed, percentage filtered)
- **Documentation Syntax**: Removed leftover comment lines causing compile errors
- **Bout Visualization**: Fixed calculation of bout summaries from presence_df
- **Import Path Resolution**: Fixed module import issues in example scripts
- **Dependency Conflicts**: Resolved scikit-learn version mismatches

### Removed
- Temporary development documentation files (REFACTOR_STATUS.md, OVERLAP_REMOVAL_ANALYSIS.md, etc.)
- Backup file (overlap_removal_backup.py)
- Old docstring remnants causing syntax errors
- **Private PyPI Index**: Removed hard-coded private repository references
- **Hard-coded Paths**: Removed development-specific file paths from code
- **SQLite Support**: Fully replaced by HDF5 (see Migration Guide in RELEASE_NOTES)
- **Python 2.x Support**: Dropped legacy Python versions
- **Profanity**: Cleaned up debug statements and code comments

### Breaking Changes
- **Database Format**: SQLite → HDF5 (requires data migration)
- **Function Signatures**: Several functions now use `radio_project` object instead of database connection
- **Python Version**: Minimum version now 3.8 (was 3.5)
- **Import Paths**: Some module reorganization (see Migration Guide)

---

## [0.0.6] - 2024-XX-XX (Internal Release)

### Added
- First official external release
- Comprehensive documentation and README
- Proper Python package structure
- .gitignore for Python projects
- CHANGELOG.md for version tracking
- CONTRIBUTING.md for external contributors
- Proper requirements.txt without private dependencies
- Input validation and error handling improvements
- Logging support throughout the codebase

### Changed
- Updated from v0.0.6 to v1.0.0 for external release
- Renamed from ABTAS to MAST throughout codebase
- Updated Python requirement from 3.5+ to 3.8+
- Modernized dependency versions (numpy, pandas, etc.)
- Removed hard-coded file paths from example scripts
- Improved code documentation with docstrings
- Cleaned up debug statements and profanity in code
- Fixed sklearn → scikit-learn in dependencies
- Updated setup.py with modern packaging standards

### Removed
- Private PyPI index reference in requirements.txt
- Hard-coded development paths from scripts
- Outdated references to SQLite (now using HDF5)
- References to Bitbucket (now on GitHub)

### Fixed
- Package installation issues
- Import path resolution in example scripts
- Dependency version conflicts
- Documentation inconsistencies

## [0.0.6] - Previous Internal Release

### Note
Previous versions (0.0.1 - 0.0.6) were internal releases at Kleinschmidt Associates.
Version history prior to 1.0.0 is available in Git commit history.
