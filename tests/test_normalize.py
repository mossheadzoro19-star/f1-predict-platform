import json

import f1_predict.ingestion.normalize as normalization
from f1_predict.ingestion.normalize import (
    normalize_entities,
    normalize_openf1_starting_grid,
    normalize_qualifying,
    normalize_races,
    normalize_results,
    normalize_season,
)


def _payload():
    races = [
        {
            "season": "2025",
            "round": "1",
            "raceName": "Test Grand Prix",
            "Circuit": {
                "circuitId": "test",
                "circuitName": "Test Circuit",
                "Location": {"lat": "12.3", "long": "45.6", "locality": "Test City", "country": "Testland"},
            },
            "date": "2025-03-01",
            "time": "12:00:00Z",
        }
    ]
    result = {
        "number": "44",
        "position": "1",
        "positionText": "1",
        "points": "25",
        "grid": "1",
        "laps": "57",
        "status": "Finished",
        "Driver": {
            "driverId": "hamilton",
            "givenName": "Lewis",
            "familyName": "Hamilton",
            "code": "HAM",
            "permanentNumber": "44",
            "nationality": "British",
        },
        "Constructor": {"constructorId": "ferrari", "name": "Ferrari", "nationality": "Italian"},
        "Time": {"millis": "5000", "time": "1:23:45.000"},
        "FastestLap": {
            "rank": "1",
            "lap": "42",
            "Time": {"millis": "90000", "time": "1:30.000"},
            "AverageSpeed": {"units": "kph", "speed": "210.5"},
        },
    }
    qualifying = {
        "number": "44",
        "position": "1",
        "Driver": result["Driver"],
        "Constructor": result["Constructor"],
        "Q1": "1:20.000",
        "Q2": "1:19.000",
        "Q3": "1:18.000",
    }
    return (
        {"MRData": {"RaceTable": {"Races": [{**races[0], "Results": [result]}]}}},
        {"MRData": {"RaceTable": {"Races": [{**races[0], "QualifyingResults": [qualifying]}]}}},
    )


def test_normalize_races():
    df = normalize_races(_payload()[0])
    assert len(df) == 1
    assert df.iloc[0]["round"] == 1
    assert df.iloc[0]["circuit_id"] == "test"


def test_normalize_results():
    df = normalize_results(_payload()[0])
    row = df.iloc[0]
    assert len(df) == 1
    assert row["driver_id"] == "hamilton"
    assert row["position"] == 1
    assert row["fastest_lap_speed"] == 210.5


def test_normalize_qualifying():
    df = normalize_qualifying(_payload()[1])
    assert len(df) == 1
    assert df.iloc[0]["q3"] == "1:18.000"


def test_normalize_entities_uses_stable_ids():
    results, qualifying = _payload()
    drivers, constructors = normalize_entities(results, qualifying)
    assert list(drivers["driver_id"]) == ["hamilton"]
    assert list(constructors["constructor_id"]) == ["ferrari"]



def _openf1_grid_payload():
    return [{
        "session": {
            "year": 2025,
            "session_key": 9876,
            "session_name": "Race",
            "session_type": "Race",
            "location": "Test City",
            "country_name": "Testland",
        },
        "starting_grid": [{"driver_number": 44, "position": 1}],
        "drivers": [{"driver_number": 44, "name_acronym": "HAM"}],
    }]


def test_normalize_openf1_starting_grid_uses_exact_canonical_ids():
    results_payload, qualifying_payload = _payload()
    races = normalize_races(results_payload)
    results = normalize_results(results_payload)
    qualifying = normalize_qualifying(qualifying_payload)
    drivers, _ = normalize_entities(results_payload, qualifying_payload)

    grid = normalize_openf1_starting_grid(
        _openf1_grid_payload(), races, drivers, qualifying, results
    )

    assert grid.to_dict("records") == [{
        "season": 2025,
        "round": 1,
        "driver_id": "hamilton",
        "constructor_id": "ferrari",
        "grid": 1,
    }]


def test_normalize_openf1_starting_grid_rejects_unmatched_event():
    results_payload, qualifying_payload = _payload()
    races = normalize_races(results_payload)
    results = normalize_results(results_payload)
    qualifying = normalize_qualifying(qualifying_payload)
    drivers, _ = normalize_entities(results_payload, qualifying_payload)
    payload = _openf1_grid_payload()
    payload[0]["session"]["location"] = "Unknown Venue"

    import pytest
    with pytest.raises(ValueError, match="exact venue/country"):
        normalize_openf1_starting_grid(
            payload, races, drivers, qualifying, results
        )


def test_normalize_openf1_starting_grid_rejects_unmapped_driver():
    results_payload, qualifying_payload = _payload()
    races = normalize_races(results_payload)
    results = normalize_results(results_payload)
    qualifying = normalize_qualifying(qualifying_payload)
    drivers, _ = normalize_entities(results_payload, qualifying_payload)
    payload = _openf1_grid_payload()
    payload[0]["drivers"][0]["name_acronym"] = "XXX"

    import pytest
    with pytest.raises(ValueError, match="exact Jolpica driver-code match"):
        normalize_openf1_starting_grid(
            payload, races, drivers, qualifying, results
        )



def test_normalize_season_uses_staging_for_all_reads_and_writes(tmp_path, monkeypatch):
    results_payload, qualifying_payload = _payload()
    staging_root = tmp_path / "staging"
    jolpica_dir = staging_root / "raw" / "jolpica" / "2025"
    fia_dir = staging_root / "raw" / "fia" / "2025"
    jolpica_dir.mkdir(parents=True)
    fia_dir.mkdir(parents=True)

    (jolpica_dir / "races.json").write_text(
        json.dumps({"MRData": {"RaceTable": {"Races": [
            results_payload["MRData"]["RaceTable"]["Races"][0]
        ]}}}),
        encoding="utf-8",
    )
    (jolpica_dir / "results.json").write_text(json.dumps(results_payload), encoding="utf-8")
    (jolpica_dir / "qualifying.json").write_text(json.dumps(qualifying_payload), encoding="utf-8")
    fia_record = {
        "season": 2025, "round": 1, "driver_id": "hamilton",
        "constructor_id": "ferrari", "grid_position": 1, "start_type": "grid",
        "car_number_raw": "44", "driver_name_raw": "Lewis Hamilton",
        "constructor_name_raw": "Ferrari", "penalty_text": "",
        "source_document_id": "FIA-2025-001",
        "source_url": "https://fia.example/final-grid.pdf",
        "document_published_at": "2025-03-01T12:00:00Z",
    }
    (fia_dir / "starting_grid.json").write_text(
        json.dumps([fia_record]), encoding="utf-8"
    )

    monkeypatch.setattr(normalization, "ROOT", tmp_path)
    canonical_output = tmp_path / "data" / "processed" / "jolpica" / "2025"
    canonical_output.mkdir(parents=True)
    sentinel = canonical_output / "sentinel.txt"
    sentinel.write_text("canonical data must remain untouched", encoding="utf-8")

    paths = normalize_season(2025, data_root=staging_root)

    assert len(paths) == 6
    assert all(path.is_relative_to(staging_root) for path in paths)
    assert all(path.exists() for path in paths)
    assert sentinel.read_text(encoding="utf-8") == "canonical data must remain untouched"
    assert not list(canonical_output.glob("*.parquet"))




def test_normalize_2025_rejects_openf1_as_fia_evidence(tmp_path):
    import pytest

    results_payload, qualifying_payload = _payload()
    base = tmp_path / "raw" / "jolpica" / "2025"
    base.mkdir(parents=True)
    (base / "races.json").write_text(json.dumps(results_payload), encoding="utf-8")
    (base / "results.json").write_text(json.dumps(results_payload), encoding="utf-8")
    (base / "qualifying.json").write_text(json.dumps(qualifying_payload), encoding="utf-8")
    openf1_dir = tmp_path / "raw" / "openf1" / "2025"
    openf1_dir.mkdir(parents=True)
    (openf1_dir / "starting_grid.json").write_text(
        json.dumps(_openf1_grid_payload()), encoding="utf-8"
    )

    with pytest.raises(FileNotFoundError, match="Every season requires curated FIA"):
        normalize_season(2025, data_root=tmp_path)



def test_normalize_pre_2023_season_from_fia_grid_without_openf1(tmp_path):
    results_payload, qualifying_payload = _payload()
    races_payload = {
        "MRData": {
            "RaceTable": {
                "Races": [{
                    **results_payload["MRData"]["RaceTable"]["Races"][0],
                    "season": "2022",
                    "round": "1",
                }]
            }
        }
    }
    results_payload["MRData"]["RaceTable"]["Races"][0]["season"] = "2022"
    results_payload["MRData"]["RaceTable"]["Races"][0]["round"] = "1"
    qualifying_payload["MRData"]["RaceTable"]["Races"][0]["season"] = "2022"
    qualifying_payload["MRData"]["RaceTable"]["Races"][0]["round"] = "1"

    base = tmp_path / "raw" / "jolpica" / "2022"
    base.mkdir(parents=True)
    (base / "races.json").write_text(json.dumps(races_payload), encoding="utf-8")
    (base / "results.json").write_text(json.dumps(results_payload), encoding="utf-8")
    (base / "qualifying.json").write_text(json.dumps(qualifying_payload), encoding="utf-8")

    fia_dir = tmp_path / "raw" / "fia" / "2022"
    fia_dir.mkdir(parents=True)
    fia_record = {
        "season": 2022,
        "round": 1,
        "driver_id": "hamilton",
        "constructor_id": "ferrari",
        "grid_position": 1,
        "start_type": "grid",
        "car_number_raw": "44",
        "driver_name_raw": "Lewis Hamilton",
        "constructor_name_raw": "Ferrari",
        "penalty_text": "",
        "source_document_id": "FIA-2022-001",
        "source_url": "https://fia.example/final-grid.pdf",
        "document_published_at": "2022-03-20T12:00:00Z",
    }
    (fia_dir / "starting_grid.json").write_text(
        json.dumps([fia_record]), encoding="utf-8"
    )

    paths = normalize_season(2022, data_root=tmp_path)

    assert len(paths) == 6
    grid = __import__("pandas").read_parquet(
        tmp_path / "processed" / "jolpica" / "2022" / "starting_grid.parquet"
    )
    assert grid.loc[0, "driver_id"] == "hamilton"
    assert grid.loc[0, "grid"] == 1
    assert grid.loc[0, "source_document_id"] == "FIA-2022-001"
