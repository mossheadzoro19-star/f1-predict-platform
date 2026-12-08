from __future__ import annotations

import re
from typing import Any, Iterable
from urllib.parse import urlparse

ENTITY_TYPES = {"driver", "constructor"}
REVIEW_STATUSES = {"pending", "accepted", "rejected"}
REQUIRED_FIELDS = {
    "entity_type", "canonical_id", "season", "raw_name", "source_system",
    "source_record_id", "source_url", "review_status", "reviewed_by",
}


def normalize_alias(value: str) -> str:
    """Normalize only case and whitespace; preserve punctuation and accents."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Alias must be a non-empty string")
    return re.sub(r"\s+", " ", value).strip().casefold()


def _validate_source_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    parsed = urlparse(value)
    return parsed.scheme == "https" and bool(parsed.netloc)


def validate_registry(
    rows: Iterable[dict[str, Any]],
    known_drivers: set[str],
    known_constructors: set[str],
) -> list[dict[str, Any]]:
    """Validate explicit, provenance-backed aliases; never infer identity."""
    validated: list[dict[str, Any]] = []
    seen: dict[tuple[str, int, str], str] = {}
    known = {"driver": known_drivers, "constructor": known_constructors}

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise TypeError(f"Registry row {index} must be an object")
        missing = REQUIRED_FIELDS - row.keys()
        if missing:
            raise ValueError(f"Registry row {index} missing fields: {sorted(missing)}")
        entity_type = row["entity_type"]
        if entity_type not in ENTITY_TYPES:
            raise ValueError(f"Unsupported entity_type at row {index}: {entity_type}")
        canonical_id = row["canonical_id"]
        if not isinstance(canonical_id, str) or not canonical_id.strip():
            raise ValueError(f"Invalid canonical_id at row {index}")
        if canonical_id not in known[entity_type]:
            raise ValueError(f"Unknown {entity_type} canonical_id at row {index}: {canonical_id}")
        season = row["season"]
        if isinstance(season, bool) or not isinstance(season, int) or season < 1950:
            raise ValueError(f"Invalid season at row {index}")
        alias = normalize_alias(row["raw_name"])
        for field in ("source_system", "source_record_id"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"Invalid {field} at row {index}")
        if not _validate_source_url(row["source_url"]):
            raise ValueError(f"source_url must be HTTPS with a host at row {index}")
        status = row["review_status"]
        if status not in REVIEW_STATUSES:
            raise ValueError(f"Invalid review_status at row {index}: {status}")
        reviewer = row["reviewed_by"]
        if status == "accepted" and (not isinstance(reviewer, str) or not reviewer.strip()):
            raise ValueError(f"Accepted alias requires reviewed_by at row {index}")
        if reviewer is not None and not isinstance(reviewer, str):
            raise ValueError(f"Invalid reviewed_by at row {index}")

        key = (entity_type, season, alias)
        prior = seen.get(key)
        if prior is not None and prior != canonical_id:
            raise ValueError(f"Ambiguous alias maps to multiple canonical IDs at row {index}")
        if prior is not None:
            raise ValueError(f"Duplicate alias entry at row {index}")
        seen[key] = canonical_id
        validated.append({**row, "normalized_alias": alias})
    return validated


class IdentityRegistry:
    """Exact season-scoped resolver over validated, explicitly reviewed aliases."""

    def __init__(
        self,
        rows: Iterable[dict[str, Any]],
        known_drivers: set[str],
        known_constructors: set[str],
    ) -> None:
        validated = validate_registry(rows, known_drivers, known_constructors)
        self._accepted = {
            (row["entity_type"], row["season"], row["normalized_alias"]): row["canonical_id"]
            for row in validated
            if row["review_status"] == "accepted"
        }

    def resolve(self, entity_type: str, season: int, raw_name: str) -> str | None:
        if entity_type not in ENTITY_TYPES:
            raise ValueError(f"Unsupported entity_type: {entity_type}")
        return self._accepted.get((entity_type, season, normalize_alias(raw_name)))
