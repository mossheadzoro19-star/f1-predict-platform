from __future__ import annotations

from unittest.mock import Mock

import json
import pytest

import f1_predict.ingestion.historical as historical

from f1_predict.data_sources.jolpica import JolpicaClient
from f1_predict.data_sources.openf1 import OpenF1Client


def test_jolpica_default_url() -> None:
    assert JolpicaClient().base_url == "https://api.jolpi.ca/ergast/f1"


def test_jolpica_page_item_count_results() -> None:
    races = [{"Results": [{"number": "1"}, {"number": "2"}]}, {"Results": [{"number": "3"}]}]
    assert JolpicaClient._page_item_count("2025/results/", races) == 3


def test_jolpica_page_item_count_qualifying() -> None:
    races = [{"QualifyingResults": [{"number": "1"}, {"number": "2"}]}]
    assert JolpicaClient._page_item_count("2025/qualifying/", races) == 2


def test_jolpica_retries_rate_limit() -> None:
    client = JolpicaClient(request_delay_seconds=0, max_retries=1)
    response_429 = Mock(status_code=429, headers={}, raise_for_status=Mock())
    response_ok = Mock(
        status_code=200,
        headers={},
        raise_for_status=Mock(),
        json=Mock(return_value={"MRData": {}}),
    )

    http_client = Mock()
    http_client.get.side_effect = [response_429, response_ok]

    result = client._get_json(http_client, "2025/results/", limit=100, offset=0)

    assert result == {"MRData": {}}
    assert http_client.get.call_count == 2


def test_openf1_default_url() -> None:
    assert OpenF1Client().base_url == "https://api.openf1.org/v1"


def test_openf1_starting_grid_uses_session_key() -> None:
    client = OpenF1Client()
    client._get_list = Mock(return_value=[{"driver_number": 1, "position": 1}])

    result = client.get_starting_grid(9876)

    assert result == [{"driver_number": 1, "position": 1}]
    client._get_list.assert_called_once_with(
        "starting_grid", {"session_key": 9876}
    )


def test_openf1_grid_ingestion_rejects_pre_2023_seasons() -> None:
    with pytest.raises(ValueError, match="only from 2023"):
        historical.ingest_openf1(2022)


def test_openf1_grid_ingestion_saves_race_grid_and_driver_metadata(tmp_path, monkeypatch) -> None:
    class FakeClient:
        def __init__(self, authenticated: bool = True) -> None:
            assert authenticated is False

        def get_sessions(self, year: int) -> list[dict]:
            return [
                {
                    "year": year,
                    "session_key": 9876,
                    "session_name": "Race",
                    "session_type": "Race",
                    "is_cancelled": False,
                },
                {"year": year, "session_key": 9877, "session_name": "Practice"},
            ]

        def get_starting_grid(self, session_key: int) -> list[dict]:
            assert session_key == 9876
            return [{"driver_number": 1, "position": 1}]

        def get_drivers(self, session_key: int) -> list[dict]:
            assert session_key == 9876
            return [{"driver_number": 1, "name_acronym": "VER"}]

    monkeypatch.setattr(historical, "ROOT", tmp_path)
    monkeypatch.setattr(historical, "OpenF1Client", FakeClient)

    canonical = tmp_path / "data/raw/openf1/2025/starting_grid.json"
    canonical.parent.mkdir(parents=True)
    canonical.write_text('{"canonical": true}', encoding="utf-8")
    staging_root = tmp_path / "staging"
    paths = historical.ingest_openf1(2025, data_root=staging_root)

    assert [path.name for path in paths] == [
        "sessions.json", "starting_grid.json", "metadata.json"
    ]
    assert canonical.read_text(encoding="utf-8") == '{"canonical": true}'
    payload = json.loads((staging_root / "raw/openf1/2025/starting_grid.json").read_text())
    assert payload[0]["session"]["session_key"] == 9876
    assert payload[0]["starting_grid"] == [{"driver_number": 1, "position": 1}]
    assert payload[0]["drivers"] == [{"driver_number": 1, "name_acronym": "VER"}]


def test_openf1_grid_ingestion_fails_when_a_race_grid_is_missing(tmp_path, monkeypatch) -> None:
    class EmptyGridClient:
        def __init__(self, authenticated: bool = True) -> None:
            pass

        def get_sessions(self, year: int) -> list[dict]:
            return [{
                "year": year,
                "session_key": 9876,
                "session_name": "Race",
                "session_type": "Race",
            }]

        def get_starting_grid(self, session_key: int) -> list[dict]:
            return []

        def get_drivers(self, session_key: int) -> list[dict]:
            return [{"driver_number": 1, "name_acronym": "VER"}]

    monkeypatch.setattr(historical, "ROOT", tmp_path)
    monkeypatch.setattr(historical, "OpenF1Client", EmptyGridClient)

    with pytest.raises(RuntimeError, match="no starting grid"):
        historical.ingest_openf1(2025)



def test_jolpica_ingestion_stages_without_touching_existing_archive(tmp_path, monkeypatch) -> None:
    class FakeClient:
        def get_season_schedule(self, year: int) -> dict:
            return {"MRData": {"RaceTable": {"Races": [{"season": str(year), "round": "1"}]}}}

        def get_season_results(self, year: int) -> dict:
            return {"MRData": {"RaceTable": {"Races": []}}}

        def get_season_qualifying(self, year: int) -> dict:
            return {"MRData": {"RaceTable": {"Races": []}}}

        def get_driver_catalogue(self) -> dict:
            return {"MRData": {"DriverTable": {"Drivers": []}}}

        def get_constructor_catalogue(self) -> dict:
            return {"MRData": {"ConstructorTable": {"Constructors": []}}}

    monkeypatch.setattr(historical, "ROOT", tmp_path)
    monkeypatch.setattr(historical, "JolpicaClient", FakeClient)

    original = tmp_path / "data/raw/jolpica/2024/races.json"
    original.parent.mkdir(parents=True)
    original.write_text('{"original": true}', encoding="utf-8")

    staging_root = tmp_path / "staging"
    paths = historical.ingest_jolpica(2024, data_root=staging_root)

    assert len(paths) == 6
    assert original.read_text(encoding="utf-8") == '{"original": true}'
    staged = staging_root / "raw/jolpica/2024/races.json"
    assert staged.exists()
    assert json.loads(staged.read_text(encoding="utf-8"))["MRData"]["RaceTable"]["Races"]


def test_raw_ingestion_refuses_to_overwrite_existing_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(historical, "ROOT", tmp_path)
    existing = tmp_path / "data/raw/jolpica/2024/races.json"
    existing.parent.mkdir(parents=True)
    existing.write_text('{"keep": true}', encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        historical._write_json("jolpica", 2024, "races.json", {"replace": True})

    assert json.loads(existing.read_text(encoding="utf-8")) == {"keep": True}



def test_jolpica_driver_catalogue_paginates_independent_driver_table(monkeypatch) -> None:
    pages = [
        {"MRData": {"total": "3", "DriverTable": {"Drivers": [{"driverId": "a"}, {"driverId": "b"}]}}},
        {"MRData": {"total": "3", "DriverTable": {"Drivers": [{"driverId": "c"}]}}},
    ]
    client = JolpicaClient(request_delay_seconds=0)
    get_json = Mock(side_effect=pages)
    monkeypatch.setattr(JolpicaClient, "_get_json", get_json)
    monkeypatch.setattr("f1_predict.data_sources.jolpica.httpx.Client", Mock(return_value=Mock(__enter__=Mock(return_value=Mock()), __exit__=Mock(return_value=False))))
    result = client.get_driver_catalogue()
    assert [row["driverId"] for row in result["MRData"]["DriverTable"]["Drivers"]] == ["a", "b", "c"]
    assert result["F1PredictIngestion"]["catalogue"]["retrieved_records"] == 3
    assert get_json.call_args_list[1].kwargs["offset"] == 2


def test_jolpica_constructor_catalogue_rejects_duplicate_ids(monkeypatch) -> None:
    payload = {"MRData": {"total": "2", "ConstructorTable": {"Constructors": [{"constructorId": "x"}, {"constructorId": "x"}]}}}
    client = JolpicaClient(request_delay_seconds=0)
    monkeypatch.setattr(JolpicaClient, "_get_json", Mock(return_value=payload))
    fake_http = Mock()
    fake_http.__enter__ = Mock(return_value=fake_http)
    fake_http.__exit__ = Mock(return_value=False)
    monkeypatch.setattr("f1_predict.data_sources.jolpica.httpx.Client", Mock(return_value=fake_http))
    with pytest.raises(ValueError, match="Duplicate constructorId"):
        client.get_constructor_catalogue()


def test_jolpica_catalogue_rejects_inconsistent_provider_total(monkeypatch) -> None:
    pages = [
        {"MRData": {"total": "3", "DriverTable": {"Drivers": [{"driverId": "a"}, {"driverId": "b"}]}}},
        {"MRData": {"total": "4", "DriverTable": {"Drivers": [{"driverId": "c"}]}}},
    ]
    client = JolpicaClient(request_delay_seconds=0)
    monkeypatch.setattr(JolpicaClient, "_get_json", Mock(side_effect=pages))
    fake_http = Mock()
    fake_http.__enter__ = Mock(return_value=fake_http)
    fake_http.__exit__ = Mock(return_value=False)
    monkeypatch.setattr("f1_predict.data_sources.jolpica.httpx.Client", Mock(return_value=fake_http))
    with pytest.raises(ValueError, match="total changed"):
        client.get_driver_catalogue()
