from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from f1_predict.data_sources.jolpica import JolpicaClient
from f1_predict.data_sources.openf1 import OpenF1Client

ROOT = Path(__file__).resolve().parents[2]


def _write_json(
    source: str,
    year: int,
    name: str,
    payload: Any,
    data_root: Path | None = None,
) -> Path:
    base = data_root if data_root is not None else ROOT / "data"
    out_dir = base / "raw" / source / str(year)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing ingestion artifact: {path}"
        )
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _write_metadata(
    source: str,
    year: int,
    endpoints: list[str],
    data_root: Path | None = None,
) -> Path:
    metadata = {
        "source": source,
        "season": year,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "endpoints": endpoints,
        "raw_data_policy": (
            "Provider records are retained in the collected response payload; "
            "pagination fragments are reconstructed and audited."
        ),
    }
    return _write_json(source, year, "metadata.json", metadata, data_root)


def ingest_jolpica(year: int, data_root: Path | None = None) -> list[Path]:
    """Download and reconstruct a season without overwriting existing artifacts."""
    client = JolpicaClient()
    files = [
        ("races.json", client.get_season_schedule(year)),
        ("results.json", client.get_season_results(year)),
        ("qualifying.json", client.get_season_qualifying(year)),
        ("driver_catalogue.json", client.get_driver_catalogue()),
        ("constructor_catalogue.json", client.get_constructor_catalogue()),
    ]
    paths = [
        _write_json("jolpica", year, name, payload, data_root)
        for name, payload in files
    ]
    paths.append(
        _write_metadata(
            "jolpica",
            year,
            [
                f"/ergast/f1/{year}/races/",
                f"/ergast/f1/{year}/results/",
                f"/ergast/f1/{year}/qualifying/",
                "/ergast/f1/drivers/",
                "/ergast/f1/constructors/",
            ],
            data_root,
        )
    )
    return paths


def cleanup_legacy_jolpica_files(year: int) -> None:
    """Remove files from the retired pre-paginated ingestion format."""
    legacy_path = ROOT / "data" / "raw" / "jolpica" / str(year) / "season_results.json"
    legacy_path.unlink(missing_ok=True)


def ingest_openf1(year: int, data_root: Path | None = None) -> list[Path]:
    """Ingest OpenF1 race sessions and their independently published grids.

    OpenF1 historical starting-grid coverage begins in 2023. This importer
    deliberately refuses older seasons rather than substituting race results.
    """
    if year < 2023:
        raise ValueError(
            "OpenF1 historical starting-grid ingestion is supported only from 2023."
        )

    client = OpenF1Client(authenticated=False)
    sessions = client.get_sessions(year)
    race_sessions = [
        session for session in sessions
        if session.get("session_name") == "Race"
        and session.get("session_type") == "Race"
        and not session.get("is_cancelled", False)
    ]
    if not race_sessions:
        raise RuntimeError(f"No OpenF1 race sessions found for {year}.")

    grid_records: list[dict[str, Any]] = []
    for session in race_sessions:
        session_key = session.get("session_key")
        if session_key is None:
            raise ValueError(f"Race session has no session_key: {session}")
        starting_grid = client.get_starting_grid(int(session_key))
        drivers = client.get_drivers(int(session_key))
        if not starting_grid:
            raise RuntimeError(
                f"OpenF1 returned no starting grid for {year} "
                f"session_key={session_key}; refusing incomplete ingestion."
            )
        if not drivers:
            raise RuntimeError(
                f"OpenF1 returned no driver metadata for {year} "
                f"session_key={session_key}; refusing unmappable grid."
            )
        grid_records.append({
            "session": session,
            "starting_grid": starting_grid,
            "drivers": drivers,
        })

    sessions_path = _write_json("openf1", year, "sessions.json", sessions, data_root)
    grid_path = _write_json("openf1", year, "starting_grid.json", grid_records, data_root)
    metadata = _write_metadata(
        "openf1", year, ["/v1/sessions", "/v1/starting_grid", "/v1/drivers"], data_root
    )
    return [sessions_path, grid_path, metadata]


def ingest_jolpica_range(
    start_year: int,
    end_year: int,
    pause_seconds: float = 2.0,
    data_root: Path | None = None,
) -> dict[int, list[Path]]:
    """Ingest multiple seasons; a custom data root enables non-destructive staging."""
    if start_year > end_year:
        raise ValueError("start_year must be <= end_year")
    if pause_seconds < 0:
        raise ValueError("pause_seconds must be >= 0")

    completed: dict[int, list[Path]] = {}
    for year in range(start_year, end_year + 1):
        print(f"\n=== Jolpica {year} ===")
        completed[year] = ingest_jolpica(year, data_root=data_root)
        if data_root is None:
            cleanup_legacy_jolpica_files(year)
        if year < end_year and pause_seconds:
            time.sleep(pause_seconds)
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest historical F1 data.")
    parser.add_argument("--year", type=int)
    parser.add_argument("--start-year", type=int)
    parser.add_argument("--end-year", type=int)
    parser.add_argument("--pause-seconds", type=float, default=2.0)
    parser.add_argument(
        "--data-root",
        type=Path,
        help=(
            "Write under this data root instead of the repository data/ directory. "
            "Use a separate path such as data/staging for safe re-ingestion."
        ),
    )
    parser.add_argument(
        "--source",
        choices=("jolpica", "openf1", "both"),
        default="jolpica",
    )
    args = parser.parse_args()

    range_mode = args.start_year is not None or args.end_year is not None
    if range_mode and (args.start_year is None or args.end_year is None):
        parser.error("--start-year and --end-year must be provided together")
    if not range_mode and args.year is None:
        parser.error("--year is required unless --start-year and --end-year are provided")
    if range_mode:
        if args.start_year > args.end_year:
            parser.error("--start-year must be <= --end-year")
        if args.source in ("openf1", "both") and args.start_year < 2023:
            parser.error("OpenF1 starting-grid ingestion is supported only from 2023; choose a range starting in 2023 or later.")
        results: dict[int, list[Path]] = {}
        for year in range(args.start_year, args.end_year + 1):
            year_paths: list[Path] = []
            if args.source in ("jolpica", "both"):
                year_paths.extend(ingest_jolpica(year, data_root=args.data_root))
                if args.data_root is None:
                    cleanup_legacy_jolpica_files(year)
            if args.source in ("openf1", "both"):
                year_paths.extend(ingest_openf1(year, data_root=args.data_root))
            results[year] = year_paths
            if year < args.end_year and args.pause_seconds:
                time.sleep(args.pause_seconds)
        print("\nMulti-season ingestion complete:")
        for year, paths in results.items():
            print(f"  {year}: {len(paths)} files")
        return

    paths: list[Path] = []
    if args.source in ("jolpica", "both"):
        paths.extend(ingest_jolpica(args.year, data_root=args.data_root))
        if args.data_root is None:
            cleanup_legacy_jolpica_files(args.year)
    if args.source in ("openf1", "both"):
        paths.extend(ingest_openf1(args.year, data_root=args.data_root))

    print("Ingestion complete:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
