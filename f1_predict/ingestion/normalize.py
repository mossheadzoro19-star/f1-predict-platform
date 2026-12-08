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


def normalize_driver_catalogue(payload: dict[str, Any]) -> pd.DataFrame:
    records = payload.get("MRData", {}).get("DriverTable", {}).get("Drivers", [])
    if not isinstance(records, list):
        raise TypeError("Jolpica DriverTable.Drivers must be a list")
    return pd.DataFrame([_driver_fields(record) for record in records])


def normalize_constructor_catalogue(payload: dict[str, Any]) -> pd.DataFrame:
    records = payload.get("MRData", {}).get("ConstructorTable", {}).get("Constructors", [])
    if not isinstance(records, list):
        raise TypeError("Jolpica ConstructorTable.Constructors must be a list")
    return pd.DataFrame([_constructor_fields(record) for record in records])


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



def _write(df: pd.DataFrame, year: int, name: str, data_root: Path | None = None) -> Path:
    base = data_root if data_root is not None else ROOT / "data"
    out_dir = base / "processed" / "jolpica" / str(year)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def _resolve_fia_identities(
    records: list[dict[str, Any]],
    registry_rows: list[dict[str, Any]],
    known_drivers: set[str],
    known_constructors: set[str],
) -> list[dict[str, Any]]:
    from f1_predict.ingestion.identity_registry import IdentityRegistry

    registry = IdentityRegistry(registry_rows, known_drivers, known_constructors)
    resolved: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        driver_id = registry.resolve("driver", int(record["season"]), record["driver_name_raw"])
        constructor_id = registry.resolve(
            "constructor", int(record["season"]), record["constructor_name_raw"]
        )
        if driver_id is None:
            raise ValueError(
                f"No accepted FIA driver alias at record {index}: {record.get('driver_name_raw')!r}"
            )
        if constructor_id is None:
            raise ValueError(
                f"No accepted FIA constructor alias at record {index}: "
                f"{record.get('constructor_name_raw')!r}"
            )
        resolved.append({**record, "driver_id": driver_id, "constructor_id": constructor_id})
    return resolved


def normalize_season(year: int, data_root: Path | None = None) -> list[Path]:
    races_payload = _load_json(year, "races.json", data_root)
    results_payload = _load_json(year, "results.json", data_root)
    qualifying_payload = _load_json(year, "qualifying.json", data_root)

    races = normalize_races(races_payload)
    results = normalize_results(results_payload)
    qualifying = normalize_qualifying(qualifying_payload)
    drivers = normalize_driver_catalogue(_load_json(year, "driver_catalogue.json", data_root))
    constructors = normalize_constructor_catalogue(_load_json(year, "constructor_catalogue.json", data_root))

    starting_grid: pd.DataFrame | None = None
    base = data_root if data_root is not None else ROOT / "data"
    expected_events = set(
        zip(races["season"].astype(int), races["round"].astype(int))
    )
    fia_path = base / "raw" / "fia" / str(year) / "starting_grid.json"
    if fia_path.exists():
        from f1_predict.ingestion.grid_contract import normalize_fia_starting_grid

        fia_records = json.loads(fia_path.read_text(encoding="utf-8"))
        registry_path = base / "raw" / "fia" / "identity_registry.json"
        if not registry_path.exists():
            raise FileNotFoundError(
                f"Missing reviewed FIA identity registry: {registry_path}"
            )
        registry_rows = json.loads(registry_path.read_text(encoding="utf-8"))
        known_drivers = set(drivers["driver_id"].dropna().astype(str))
        known_constructors = set(constructors["constructor_id"].dropna().astype(str))
        fia_records = _resolve_fia_identities(
            fia_records, registry_rows, known_drivers, known_constructors
        )
        starting_grid = normalize_fia_starting_grid(
            fia_records,
            season=year,
            expected_events=expected_events,
            known_drivers=known_drivers,
            known_constructors=known_constructors,
        )
    else:
        raise FileNotFoundError(
            f"Missing authoritative FIA final-grid input: {fia_path}. "
            "Every season requires curated FIA final-grid evidence; OpenF1 and "
            "race-result grid values are not accepted as substitutes."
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
