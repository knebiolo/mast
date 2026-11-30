# Thompson Falls 2026 PIT analysis (UTC 2026-11-09)

Files touched: pymast/parsers.py (PIT tab-delimited reader export; PIT_Multiple compact ladder format site/HextTAG/detected/antenna, CSV or XLSX), pymast/radio_project.py (make_recaptures_table pit_study fixes), tests/test_pit_tsv_parser.py.
Project: K:\Jobs\3671\014\Analysis\2026\pit_analysis_2026_v2.py -> tfalls_2026_v2.h5, Output\ (state_table_obj1/obj2.csv, validation_by_receiver.csv, orphan_tags.csv, run_v2.log). Old tbl* backed up as *.bak_v1.
Why: Kristi feedback - drop 1699, her receiver names/states, add Biomark ladder antennas 1-5, state models 1 and 2, validate.
Tests: pit/parser tests 4 passed, 6 skipped (need local env data). Full suite not run.
Risks: PIT classification is a pass-through (no Naive Bayes); duplicate-flagged reads retained; Obj 2 states are 4/5 (non-contiguous) and 4<->5 chatter is heavy (max 150 per fish); 119 orphan 3DD tags; docs not updated.
Next: confirm with Kristi orphan tags, chatter handling (adjacency filter/bucket), duplicate-read policy, cjs (script 08).
