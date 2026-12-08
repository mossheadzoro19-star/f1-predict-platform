# Identity Registry Contract

## Purpose
The registry explicitly maps provider- or FIA-supplied names to canonical Jolpica driver and constructor IDs. It is an auditable identity layer, not a fuzzy matcher.

## Required fields
Each alias row contains: `entity_type` (`driver` or `constructor`), `canonical_id`, integer `season`, `raw_name`, `source_system`, `source_record_id`, HTTPS `source_url`, `review_status` (`pending`, `accepted`, or `rejected`), and `reviewed_by`.

## Resolution rules
- Keys are exact within `(entity_type, season, normalized_alias)`.
- Normalization collapses whitespace and applies Unicode-aware case folding only. Punctuation, accents, and meaningful tokens are preserved.
- Only `accepted` rows resolve. Pending and rejected rows never resolve.
- Canonical IDs must exist in the independent Jolpica driver or constructor catalogue.
- Duplicate aliases and aliases mapping to different canonical IDs are rejected.
- Accepted mappings require a reviewer and source provenance.

## Non-goals
No matching by car number, permanent number, fuzzy name similarity, team similarity, or inferred driver/constructor relationships. The validator does not create aliases or silently repair data.

## Integration gate
Populate aliases only from inspected source evidence, record the source document/record and reviewer, and review ambiguous cases manually. FIA grid normalization must fail closed when an entrant has no accepted alias.
