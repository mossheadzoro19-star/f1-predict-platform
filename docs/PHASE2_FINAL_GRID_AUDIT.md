# Phase 2 — FIA final-grid coverage audit

**Status: OPEN — source discovery is not equivalent to validated grid coverage.**

## Scope and policy

The target population is the official final starting roster published before the formation lap. Numbered-grid starters and pit-lane starters are eligible. Explicit withdrawals before final-grid publication are excluded. A listed entrant who later records DNS or zero laps remains eligible.

The official FIA final starting-grid document (or a documented reconstruction from the official sprint classification plus all applicable race-grid decisions) is the authority. Jolpica race-result `grid` values are never a fallback.

## Season-level source discovery

The source-catalogue pass located event-level FIA document chains for the 173 completed races in 2018–2025. This is a discovery result only; it does not claim all PDFs were extracted, all populations reconstructed, or all identities mapped.

| Season | Completed races | Source-chain discovery | Known exceptions / notes | Validation status |
|---|---:|---:|---|---|
| 2018 | 21 | 21/21 | Event catalogue audit | Open: PDF extraction and identity reconciliation |
| 2019 | 21 | 21/21 | Event catalogue audit | Open: PDF extraction and identity reconciliation |
| 2020 | 17 | 17/17 | 2020 Australian GP cancelled; two PDFs directly inspected in earlier pass | Open: remaining PDF extraction and identity reconciliation |
| 2021 | 22 | 22/22 source chains | British GP requires sprint result plus race-grid decisions; Styrian GP Doc 42 resolves earlier catalogue gap | Open: reconstructed population and identity reconciliation |
| 2022 | 22 | 22/22 | Japanese GP revised Doc 42 supersedes original Doc 38 | Open: PDF extraction and identity reconciliation |
| 2023 | 22 | 22/22 completed races | Emilia Romagna GP cancelled; Bahrain duplicate final-grid documents; later Doc 34 selected; São Paulo URL slug requires encoding | Open: PDF extraction and identity reconciliation |
| 2024 | 24 | 24/24 | Several inspected edge cases include pit-lane starters and withdrawals; inspection depth varies by event | Open: complete row-level extraction and identity reconciliation |
| 2025 | 24 | 24/24 | Spain, São Paulo, Las Vegas and Qatar include pit-lane/withdrawal edge cases | Open: complete row-level extraction and identity reconciliation |
| **Total** | **173** | **173 source chains located** | Source discovery only | **Not accepted** |

## Known edge cases that the contract must preserve

- 2021 British GP: do not use the sprint's provisional starting grid as Sunday's race grid. Reconstruct from sprint classification and all applicable decisions; Sergio Perez is a pit-lane starter.
- 2022 Japanese GP: select revised FIA Doc 42, not original Doc 38.
- 2023 Bahrain: later Doc 34 supersedes Doc 29; do not merge.
- 2025 Spanish GP: 19 numbered positions, Yuki Tsunoda pit lane, Lance Stroll withdrawn.
- 2025 São Paulo, Las Vegas and Qatar: pit-lane starters are outside the numbered grid and remain eligible.

## Required row-level audit output

For every eligible starter, the curated raw record must preserve:

- season, round, canonical driver ID and constructor ID
- raw FIA driver name, constructor name and car number
- numbered position or null for pit-lane start
- start type, penalty text and withdrawal disposition
- selected FIA document ID, URL and publication timestamp

The normalizer in `f1_predict.ingestion.grid_contract` validates curated records and emits eligible starters. It does not parse PDF layouts or resolve identity from raw strings. Those remain explicit evidence-acquisition and mapping tasks.

## Acceptance gates

A season is accepted only when all gates pass:

1. Every completed calendar event has exactly one selected final-grid document or documented reconstruction.
2. Every page/column/section has been extracted and checked, including pit-lane and withdrawn sections.
3. One authoritative revision is selected per event; superseded revisions are retained as provenance, not merged.
4. Every eligible raw FIA driver and constructor identity resolves through an explicit registry.
5. Numbered positions are unique and valid; pit-lane entrants have null grid position.
6. Eligible population equals numbered-grid starters plus pit-lane starters; withdrawals are excluded.
7. No duplicate event-driver keys, unknown IDs, missing provenance, or result-grid fallbacks remain.
8. The complete staged rebuild and feature population audit pass.

**Phase 2 must remain on HOLD until these gates pass for all seasons 2018–2025.**
