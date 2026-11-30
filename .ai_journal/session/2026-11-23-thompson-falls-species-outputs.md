# Thompson Falls Species Outputs (UTC 2026-11-23T15:50:40Z)

## Request
Kristi requested Objective 1 and Objective 2 time-to-event outputs split by species, organized by objective and species, by Tuesday 2026-12-01.

## Work completed
- Created `K:\Jobs\3671\014\Analysis\2026\Output\by species\` with species-named folders and nested `Objective 1` / `Objective 2` folders.
- Each objective/species folder contains the species-filtered state table, `tte.csv`, `state_table.csv`, `count_table.csv`, and `movement_summary.csv`.
- Added `summary_by_species.csv` at the new output root.
- Preserved existing `Output\all species\` results and `tfalls_2026_v5.h5`.
- Removed the temporary export driver from the repository.

## Validation
- Existing aggregate TTE state tables matched Kristi's requested unique-fish counts exactly: Objective 1 = 265 across 8 species; Objective 2 = 218 across 7 species.
- Validated all 15 staged species/objective folders, each unique-fish count, and required output files before promoting the staging folder to `by species`.
- Per-species summaries were calculated from the validated aggregate state tables; raw PIT import/classification and HDF5 TTE processing were not rerun.

## Open risks
- These are species-filtered exports and recomputed summary tables from the existing v5 aggregate TTE outputs, not an independent rerun from raw detections.
- The prior PIT-analysis questions recorded in `2026-thompson-falls-pit.md` (orphan tags, duplicate reads, and Obj 2 state 4/5 chatter) were not changed or re-evaluated in this output-only task.
