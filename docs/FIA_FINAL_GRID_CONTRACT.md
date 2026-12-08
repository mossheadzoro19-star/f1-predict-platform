# FIA final starting-grid contract

## Purpose

The official FIA *Final Starting Grid* is the authoritative source for the pre-race entrant population and numbered grid positions. OpenF1 may remain a supplemental source, but it is not the historical authority for 2018–2025 and must not silently substitute for FIA evidence.

## Curated raw input

Store one curated file per season at:

`data/raw/fia/<season>/starting_grid.json`

The file is a list of records transcribed from the selected official FIA final-grid document. Each row must contain:

- `season`, `round`
- `driver_id`, `constructor_id`: canonical Jolpica IDs resolved through an explicit identity registry
- `grid_position`: positive integer for a numbered-grid starter; JSON null for pit-lane or withdrawn entries
- `start_type`: `grid`, `pit_lane`, or `withdrawn`
- `car_number_raw`, `driver_name_raw`, `constructor_name_raw`
- `penalty_text`
- `source_document_id`, `source_url`, `document_published_at`

Do not map FIA car numbers to Jolpica permanent numbers. Do not infer canonical identity from fuzzy name matching. An unresolved driver or constructor is a hard error.

## Revision and population rules

1. Select exactly one authoritative final-grid revision per event. Never merge superseded and revised grids.
2. A numbered starter has a unique positive grid position.
3. A pit-lane starter remains eligible with a null grid position.
4. A driver explicitly withdrawn before final grid publication is retained in raw evidence as `withdrawn` but excluded from the eligible population.
5. A final-grid entrant who later records DNS or zero laps remains in the pre-race population.
6. Race results are labels and post-race history only; never use result `grid` values as a fallback.
7. Require complete event coverage against the season calendar. Unknown identities, duplicate drivers, duplicate positions, mixed document revisions, and missing provenance fail closed.

## Normalized output

`starting_grid.parquet` contains eligible starters only and retains:

- canonical event and driver identifiers
- nullable `grid` position
- `start_type`
- raw FIA car number, driver and constructor names
- penalty text
- selected source document ID, URL and publication timestamp

The feature builder must count both numbered-grid and pit-lane starters in field size, and must not coerce a pit-lane start into an invented grid position.

## Acceptance evidence

A season is not complete merely because all FIA document URLs have been found. Each race requires:
- selected final-grid document and publication timestamp
- complete row extraction including pit-lane and withdrawn sections
- resolved canonical driver and constructor IDs
- population reconciliation
- unique grid positions and no duplicate drivers
- a validation report with unresolved exceptions explicitly listed

PDF extraction remains a separate evidence-acquisition step. This contract validates curated rows; it does not claim to parse FIA PDFs automatically.
