from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def _load_json(year: int, name: str, data_root: Path | None = None) -> dict[str, Any]:
    base = data_root if data_root is not None else ROOT / "data"
    path = base / "raw" / "jolpica" / str(year) / name
    if not path.exists():
        raise FileNotFoundError(f"Missing raw file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _table(payload: dict[str, Any], key: str) -> list[dict[str, Any]]:
    races = payload.get("MRData", {}).get("RaceTable", {}).get("Races", [])
    rows: list[dict[str, Any]] = []
    for race in races:
        for item in race.get(key, []):
            row = dict(item)
            row["_race"] = race
            rows.append(row)
    return rows


def _race_fields(race: dict[str, Any]) -> dict[str, Any]:
    circuit = race.get("Circuit") or {}
    location = circuit.get("Location") or {}
    return {
        "season": int(race["season"]),
        "round": int(race["round"]),
        "race_name": race.get("raceName"),
        "circuit_id": circuit.get("circuitId"),
        "circuit_name": circuit.get("circuitName"),
        "country": location.get("country"),
        "locality": location.get("locality"),
        "latitude": location.get("lat"),
        "longitude": location.get("long"),
        "date": race.get("date"),
        "time": race.get("time"),
    }


def normalize_races(payload: dict[str, Any]) -> pd.DataFrame:
    races = payload.get("MRData", {}).get("RaceTable", {}).get("Races", [])
    return pd.DataFrame([_race_fields(race) for race in races])


def _driver_fields(driver: dict[str, Any]) -> dict[str, Any]:
    return {
        "driver_id": driver.get("driverId"),
        "given_name": driver.get("givenName"),
        "family_name": driver.get("familyName"),
        "code": driver.get("code"),
        "permanent_number": driver.get("permanentNumber"),
        "nationality": driver.get("nationality"),
    }


def _constructor_fields(constructor: dict[str, Any]) -> dict[str, Any]:
    return {
        "constructor_id": constructor.get("constructorId"),
        "name": constructor.get("name"),
        "nationality": constructor.get("nationality"),
    }


def normalize_entities(results_payload: dict[str, Any], qualifying_payload: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    drivers: dict[str, dict[str, Any]] = {}
    constructors: dict[str, dict[str, Any]] = {}

    for payload, key in ((results_payload, "Results"), (qualifying_payload, "QualifyingResults")):
        for row in _table(payload, key):
            driver = row.get("Driver") or {}
            constructor = row.get("Constructor") or {}
            driver_id = driver.get("driverId")
            constructor_id = constructor.get("constructorId")
            if driver_id:
                drivers[driver_id] = _driver_fields(driver)
            if constructor_id:
                constructors[constructor_id] = _constructor_fields(constructor)

    return (
        pd.DataFrame(sorted(drivers.values(), key=lambda x: x["driver_id"])),
        pd.DataFrame(sorted(constructors.values(), key=lambda x: x["constructor_id"])),
    )


def _base_result_fields(row: dict[str, Any]) -> dict[str, Any]:
    race = row["_race"]
    driver = row.get("Driver") or {}
    constructor = row.get("Constructor") or {}
    return {
        "season": int(race["season"]),
        "round": int(race["round"]),
        "driver_id": driver.get("driverId"),
        "constructor_id": constructor.get("constructorId"),
    }


def _nullable_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_results(payload: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in _table(payload, "Results"):
        result = _base_result_fields(row)
        fastest = row.get("FastestLap") or {}
        speed = fastest.get("AverageSpeed") or {}
        time = row.get("Time") or {}
        fastest_time = fastest.get("Time") or {}
        result.update(
            {
                "number": _nullable_int(row.get("number")),
                "position": _nullable_int(row.get("position")),
                "position_text": row.get("positionText"),
                "points": float(row["points"]) if row.get("points") not in (None, "") else None,
                "grid": _nullable_int(row.get("grid")),
                "laps": _nullable_int(row.get("laps")),
                "status": row.get("status"),
                "race_time": time.get("time"),
                "race_time_millis": _nullable_int(time.get("millis")),
                "fastest_lap_rank": _nullable_int(fastest.get("rank")),
                "fastest_lap": _nullable_int(fastest.get("lap")),
                "fastest_lap_time": fastest_time.get("time"),
                "fastest_lap_time_millis": _nullable_int(fastest_time.get("millis")),
                "fastest_lap_speed": float(speed["speed"]) if speed.get("speed") not in (None, "") else None,
                "fastest_lap_speed_units": speed.get("units"),
            }
        )
        rows.append(result)
    return pd.DataFrame(rows)


def normalize_qualifying(payload: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in _table(payload, "QualifyingResults"):
        base = _base_result_fields(row)
        base.update(
            {
                "number": _nullable_int(row.get("number")),
                "position": _nullable_int(row.get("position")),
                "q1": row.get("Q1"),
                "q2": row.get("Q2"),
                "q3": row.get("Q3"),
            }
        )
        rows.append(base)
    return pd.DataFrame(rows)



def _identity_token(value: Any) -> str:
    """Normalize text for exact, case-insensitive identity comparisons."""
    return " ".join(str(value or "").strip().casefold().split())


def normalize_openf1_starting_grid(
    payload: list[dict[str, Any]],
    races: pd.DataFrame,
    drivers: pd.DataFrame,
    qualifying: pd.DataFrame,
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Map raw OpenF1 grids to canonical Jolpica IDs using exact identities.

    Event matching requires exact normalized venue and country. Driver matching
    requires an exact OpenF1 acronym to Jolpica driver code. Constructor identity
    is taken from that driver's same-event qualifying or result record. Ambiguous
    or missing mappings fail closed; no fuzzy matching or result-grid fallback
    is performed.
    """
    required_races = {"season", "round", "locality", "country"}
    required_drivers = {"driver_id", "code"}
    required_event_driver = {"season", "round", "driver_id", "constructor_id"}
    for name, frame, required in (
        ("races", races, required_races),
        ("drivers", drivers, required_drivers),
        ("qualifying", qualifying, required_event_driver),
        ("results", results, required_event_driver),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing required columns: {sorted(missing)}")

    if races.duplicated(["season", "round"]).any():
        raise ValueError("Jolpica races contain duplicate season/round keys")
    driver_codes = drivers.dropna(subset=["code", "driver_id"]).copy()
    driver_codes["_code"] = driver_codes["code"].map(_identity_token)
    if driver_codes["_code"].duplicated().any():
        duplicates = sorted(driver_codes.loc[driver_codes["_code"].duplicated(False), "_code"].unique())
        raise ValueError(f"Ambiguous Jolpica driver codes: {duplicates}")
    driver_by_code = dict(zip(driver_codes["_code"], driver_codes["driver_id"]))

    constructor_by_event_driver: dict[tuple[int, int, str], set[str]] = {}
    for frame in (qualifying, results):
        for row in frame.dropna(subset=["driver_id", "constructor_id"]).to_dict("records"):
            key = (int(row["season"]), int(row["round"]), str(row["driver_id"]))
            constructor_by_event_driver.setdefault(key, set()).add(str(row["constructor_id"]))

    race_lookup: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for race in races.to_dict("records"):
        key = (_identity_token(race.get("locality")), _identity_token(race.get("country")))
        race_lookup.setdefault(key, []).append((int(race["season"]), int(race["round"])))

    output: list[dict[str, Any]] = []
    seen_events: set[tuple[int, int]] = set()
    for record in payload:
        session = record.get("session") or {}
        season = _nullable_int(session.get("year"))
        venue_key = (
            _identity_token(session.get("location")),
            _identity_token(session.get("country_name")),
        )
        candidates = race_lookup.get(venue_key, [])
        if season is None:
            raise ValueError(f"OpenF1 session has no valid year: {session}")
        candidates = [key for key in candidates if key[0] == season]
        if len(candidates) != 1:
            raise ValueError(
                f"Could not uniquely map OpenF1 event by exact venue/country: "
                f"season={season}, venue={venue_key}, matches={candidates}"
            )
        event_key = candidates[0]
        if event_key in seen_events:
            raise ValueError(f"Duplicate OpenF1 race session for Jolpica event {event_key}")
        seen_events.add(event_key)

        metadata_by_number: dict[int, str] = {}
        for driver in record.get("drivers") or []:
            number = _nullable_int(driver.get("driver_number"))
            acronym = _identity_token(driver.get("name_acronym"))
            if number is None or not acronym:
                raise ValueError(f"OpenF1 driver metadata is incomplete: {driver}")
            if number in metadata_by_number:
                raise ValueError(f"Duplicate OpenF1 driver number {number} in {event_key}")
            metadata_by_number[number] = acronym

        grid_rows = record.get("starting_grid") or []
        if not grid_rows:
            raise ValueError(f"OpenF1 starting grid is empty for {event_key}")
        event_output: list[dict[str, Any]] = []
        seen_numbers: set[int] = set()
        seen_positions: set[int] = set()
        for grid_row in grid_rows:
            number = _nullable_int(grid_row.get("driver_number"))
            position = _nullable_int(grid_row.get("position"))
            if number is None or position is None or number <= 0 or position <= 0:
                raise ValueError(f"Invalid OpenF1 grid row for {event_key}: {grid_row}")
            if number in seen_numbers or position in seen_positions:
                raise ValueError(f"Duplicate driver number or grid position for {event_key}")
            seen_numbers.add(number)
            seen_positions.add(position)
            acronym = metadata_by_number.get(number)
            if acronym is None:
                raise ValueError(
                    f"No OpenF1 driver metadata for number {number} in {event_key}"
                )
            driver_id = driver_by_code.get(acronym)
            if driver_id is None:
                raise ValueError(
                    f"No exact Jolpica driver-code match for OpenF1 acronym "
                    f"{acronym!r} in {event_key}"
                )
            constructor_ids = constructor_by_event_driver.get(
                (event_key[0], event_key[1], str(driver_id)), set()
            )
            if len(constructor_ids) != 1:
                raise ValueError(
                    f"Could not uniquely map constructor for driver={driver_id} "
                    f"in {event_key}: {sorted(constructor_ids)}"
                )
            event_output.append({
                "season": event_key[0],
                "round": event_key[1],
                "driver_id": str(driver_id),
                "constructor_id": next(iter(constructor_ids)),
                "grid": position,
            })
        output.extend(event_output)

    frame = pd.DataFrame(
        output, columns=["season", "round", "driver_id", "constructor_id", "grid"]
    )
    if frame.empty:
        raise ValueError("No OpenF1 starting-grid rows were normalized")
    if frame.duplicated(["season", "round", "driver_id"]).any():
        raise ValueError("Normalized OpenF1 grid has duplicate race/driver keys")
    return frame.sort_values(["season", "round", "grid"]).reset_index(drop=True)


def _write(df: pd.DataFrame, year: int, name: str, data_root: Path | None = None) -> Path:
    base = data_root if data_root is not None else ROOT / "data"
    out_dir = base / "processed" / "jolpica" / str(year)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def normalize_season(year: int, data_root: Path | None = None) -> list[Path]:
    races_payload = _load_json(year, "races.json", data_root)
    results_payload = _load_json(year, "results.json", data_root)
    qualifying_payload = _load_json(year, "qualifying.json", data_root)

    races = normalize_races(races_payload)
    results = normalize_results(results_payload)
    qualifying = normalize_qualifying(qualifying_payload)
    drivers, constructors = normalize_entities(results_payload, qualifying_payload)

    starting_grid: pd.DataFrame | None = None
    base = data_root if data_root is not None else ROOT / "data"
    expected_events = set(
        zip(races["season"].astype(int), races["round"].astype(int))
    )
    fia_path = base / "raw" / "fia" / str(year) / "starting_grid.json"
    if fia_path.exists():
        from f1_predict.ingestion.grid_contract import normalize_fia_starting_grid

        fia_records = json.loads(fia_path.read_text(encoding="utf-8"))
        starting_grid = normalize_fia_starting_grid(
            fia_records,
            season=year,
            expected_events=expected_events,
            known_drivers=set(drivers["driver_id"].dropna().astype(str)),
            known_constructors=set(constructors["constructor_id"].dropna().astype(str)),
        )
    elif year >= 2023:
        # Compatibility path for existing OpenF1 experiments. This is not
        # sufficient evidence for Phase 2 final-grid acceptance: OpenF1 does
        # not encode the complete FIA pit-lane/withdrawal/revision contract.
        openf1_path = base / "raw" / "openf1" / str(year) / "starting_grid.json"
        if not openf1_path.exists():
            raise FileNotFoundError(
                f"Missing authoritative FIA final-grid input: {fia_path}. "
                "OpenF1 compatibility input is also missing; race-result grid "
                "values are never an allowed fallback."
            )
        openf1_payload = json.loads(openf1_path.read_text(encoding="utf-8"))
        starting_grid = normalize_openf1_starting_grid(
            openf1_payload, races, drivers, qualifying, results
        )
        starting_grid["start_type"] = "grid"
    else:
        raise FileNotFoundError(
            f"Missing authoritative FIA final-grid input: {fia_path}. "
            "OpenF1 historical starting-grid coverage is unavailable for this season."
        )

    actual_events = set(
        zip(starting_grid["season"].astype(int), starting_grid["round"].astype(int))
    )
    if expected_events != actual_events:
        raise ValueError(
            f"Final starting-grid event coverage mismatch for {year}: "
            f"missing={sorted(expected_events - actual_events)}, "
            f"unexpected={sorted(actual_events - expected_events)}"
        )

    paths = [
        _write(races, year, "races", data_root),
        _write(drivers, year, "drivers", data_root),
        _write(constructors, year, "constructors", data_root),
        _write(qualifying, year, "qualifying", data_root),
        _write(results, year, "race_results", data_root),
    ]
    if starting_grid is not None:
        paths.append(_write(starting_grid, year, "starting_grid", data_root))
    return paths


def normalize_range(start_year: int, end_year: int, pause_seconds: float = 0.5, data_root: Path | None = None) -> dict[int, list[Path]]:
    """Normalize multiple already-ingested Jolpica seasons."""
    import time

    if start_year > end_year:
        raise ValueError("start_year must be <= end_year")
    if pause_seconds < 0:
        raise ValueError("pause_seconds must be >= 0")

    completed: dict[int, list[Path]] = {}
    for year in range(start_year, end_year + 1):
        print(f"\n=== Normalize Jolpica {year} ===")
        completed[year] = normalize_season(year, data_root=data_root)
        if year < end_year and pause_seconds:
            time.sleep(pause_seconds)
    return completed

def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize Jolpica raw season data into Parquet tables.")
    parser.add_argument("--year", type=int)
    parser.add_argument("--start-year", type=int)
    parser.add_argument("--end-year", type=int)
    parser.add_argument("--pause-seconds", type=float, default=0.5)
    parser.add_argument("--data-root", type=Path, help="Read raw inputs and write processed outputs under this isolated data root.")
    args = parser.parse_args()

    range_mode = args.start_year is not None or args.end_year is not None
    if range_mode and (args.start_year is None or args.end_year is None):
        parser.error("--start-year and --end-year must be provided together")
    if not range_mode and args.year is None:
        parser.error("--year is required unless --start-year and --end-year are provided")

    if range_mode:
        results = normalize_range(args.start_year, args.end_year, args.pause_seconds, data_root=args.data_root)
        print("\nMulti-season normalization complete:")
        for year, paths in results.items():
            print(f"  {year}: {len(paths)} files")
        return

    print("Normalization complete:")
    for path in normalize_season(args.year, data_root=args.data_root):
        print(f"  {path}")


if __name__ == "__main__":
    main()
