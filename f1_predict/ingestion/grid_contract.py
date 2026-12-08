from __future__ import annotations

from datetime import datetime
from typing import Any
from urllib.parse import urlparse

import pandas as pd

GRID_COLUMNS = [
    "season", "round", "driver_id", "constructor_id", "grid",
    "start_type", "car_number_raw", "driver_name_raw",
    "constructor_name_raw", "penalty_text", "source_document_id",
    "source_url", "document_published_at",
]
REQUIRED_FIELDS = {
    "season", "round", "driver_id", "constructor_id", "grid_position",
    "start_type", "car_number_raw", "driver_name_raw",
    "constructor_name_raw", "penalty_text", "source_document_id",
    "source_url", "document_published_at",
}


def normalize_fia_starting_grid(
    records: list[dict[str, Any]],
    *,
    season: int,
    expected_events: set[tuple[int, int]],
    known_drivers: set[str],
    known_constructors: set[str],
) -> pd.DataFrame:
    """Validate manually extracted FIA final-grid rows and emit eligible starters.

    The input is a curated transcription of the official *final* grid, not a
    PDF parser. Driver and constructor IDs must already be resolved through an
    explicit identity registry. Unknown identities fail closed.

    Records with start_type='withdrawn' are retained in the raw source JSON
    for audit but excluded from the eligible starting population.
    """
    if not records:
        raise ValueError("FIA final-grid input is empty")

    output: list[dict[str, Any]] = []
    seen_driver_keys: set[tuple[int, int, str]] = set()
    seen_positions: dict[tuple[int, int], set[int]] = {}
    seen_event_sources: dict[tuple[int, int], set[tuple[str, str]]] = {}
    seen_events: set[tuple[int, int]] = set()

    for index, record in enumerate(records):
        missing = REQUIRED_FIELDS - set(record)
        if missing:
            raise ValueError(
                f"FIA grid record {index} missing required fields: {sorted(missing)}"
            )
        row_season = int(record["season"])
        round_number = int(record["round"])
        if row_season != season:
            raise ValueError(
                f"FIA grid season mismatch at record {index}: {row_season} != {season}"
            )
        if round_number <= 0:
            raise ValueError(f"Invalid FIA round at record {index}: {round_number}")

        event = (row_season, round_number)
        seen_events.add(event)
        driver_id = str(record["driver_id"]).strip()
        constructor_id = str(record["constructor_id"]).strip()
        for field in ("car_number_raw", "driver_name_raw", "constructor_name_raw"):
            if record[field] is None or not str(record[field]).strip():
                raise ValueError(f"Empty raw FIA identity field {field!r} at {event}")
        if not driver_id or driver_id not in known_drivers:
            raise ValueError(
                f"Unresolved FIA driver identity at {event}: {record.get('driver_name_raw')!r}"
            )
        if not constructor_id or constructor_id not in known_constructors:
            raise ValueError(
                f"Unresolved FIA constructor identity at {event}: "
                f"{record.get('constructor_name_raw')!r}"
            )

        driver_key = (*event, driver_id)
        if driver_key in seen_driver_keys:
            raise ValueError(f"Duplicate FIA driver in final grid: {driver_key}")
        seen_driver_keys.add(driver_key)

        start_type = str(record["start_type"]).strip().lower()
        if start_type not in {"grid", "pit_lane", "withdrawn"}:
            raise ValueError(f"Unsupported FIA start_type at {event}: {start_type!r}")

        raw_position = record["grid_position"]
        if start_type == "grid":
            if raw_position is None:
                raise ValueError(f"Numbered FIA grid starter has null position: {driver_key}")
            if isinstance(raw_position, bool):
                raise ValueError(f"Invalid FIA grid position for {driver_key}: {raw_position}")
            position = int(raw_position)
            if position <= 0 or float(raw_position) != position:
                raise ValueError(f"Invalid FIA grid position for {driver_key}: {raw_position}")
            positions = seen_positions.setdefault(event, set())
            if position in positions:
                raise ValueError(f"Duplicate FIA grid position {position} at {event}")
            positions.add(position)
        else:
            if raw_position is not None:
                raise ValueError(
                    f"{start_type} driver must have null grid_position: {driver_key}"
                )
            position = None

        document_id = str(record["source_document_id"]).strip()
        source_url = str(record["source_url"]).strip()
        published_at = str(record["document_published_at"]).strip()
        parsed_url = urlparse(source_url)
        if not document_id or parsed_url.scheme != "https" or not parsed_url.netloc or not published_at:
            raise ValueError(f"Incomplete FIA document provenance at {event}: {record}")
        try:
            publication_time = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(
                f"Invalid FIA document publication timestamp at {event}: {published_at!r}"
            ) from exc
        if publication_time.tzinfo is None or publication_time.utcoffset() is None:
            raise ValueError(
                f"FIA document publication timestamp must include timezone at {event}: "
                f"{published_at!r}"
            )

        source_key = (document_id, source_url)
        event_sources = seen_event_sources.setdefault(event, set())
        event_sources.add(source_key)
        if len(event_sources) > 1:
            raise ValueError(
                f"Mixed FIA final-grid documents within event {event}; "
                "select one authoritative revision per race"
            )

        if start_type == "withdrawn":
            continue

        output.append({
            "season": row_season,
            "round": round_number,
            "driver_id": driver_id,
            "constructor_id": constructor_id,
            "grid": position,
            "start_type": start_type,
            "car_number_raw": str(record["car_number_raw"]),
            "driver_name_raw": str(record["driver_name_raw"]),
            "constructor_name_raw": str(record["constructor_name_raw"]),
            "penalty_text": str(record["penalty_text"]),
            "source_document_id": document_id,
            "source_url": source_url,
            "document_published_at": published_at,
        })

    missing_events = expected_events - seen_events
    unexpected_events = seen_events - expected_events
    if missing_events or unexpected_events:
        raise ValueError(
            f"FIA final-grid event coverage mismatch: missing={sorted(missing_events)}, "
            f"unexpected={sorted(unexpected_events)}"
        )

    for event in expected_events:
        if not any((row["season"], row["round"]) == event for row in output):
            raise ValueError(f"FIA final grid has no eligible starters for {event}")
        positions = seen_positions.get(event, set())
        if positions and positions != set(range(1, max(positions) + 1)):
            raise ValueError(
                f"FIA numbered grid positions are not contiguous at {event}: "
                f"{sorted(positions)}"
            )

    frame = pd.DataFrame(output, columns=GRID_COLUMNS)
    if frame.empty:
        raise ValueError("FIA final-grid input contains no eligible starters")
    if frame.duplicated(["season", "round", "driver_id"]).any():
        raise ValueError("Normalized FIA grid has duplicate race/driver keys")
    # Keep grid positions as nullable integers. A float column would turn
    # pit-lane nulls into NaN and lose the integer schema contract.
    frame["grid"] = pd.array(frame["grid"], dtype="Int64")
    return frame.sort_values(
        ["season", "round", "grid"], na_position="last", kind="stable"
    ).reset_index(drop=True)
