import pytest

from f1_predict.data_sources.jolpica import JolpicaClient


def _race_fragment(collection: str, records: list[dict]) -> dict:
    return {
        "season": "2024",
        "round": "6",
        "raceName": "Miami Grand Prix",
        "date": "2024-05-05",
        "url": "https://example.test/miami",
        collection: records,
    }


def test_results_pagination_counts_driver_records():
    pages = [
        {"Results": [{"Driver": {"driverId": "a"}}]},
        {"Results": [
            {"Driver": {"driverId": "b"}},
            {"Driver": {"driverId": "c"}},
        ]},
    ]
    assert JolpicaClient._page_item_count("2024/results/", pages) == 3


def test_qualifying_pagination_counts_driver_records():
    pages = [
        {"QualifyingResults": [{"Driver": {"driverId": "a"}}]},
        {"QualifyingResults": [{"Driver": {"driverId": "b"}}]},
    ]
    assert JolpicaClient._page_item_count("2019/qualifying/", pages) == 2


def test_lap_pagination_counts_nested_timing_records():
    pages = [
        {"Laps": [
            {"number": "1", "Timings": [{"driverId": "a"}]},
            {"number": "2", "Timings": [{"driverId": "a"}]},
        ]},
        {"Laps": [{"number": "2", "Timings": [{"driverId": "b"}]}]},
    ]
    assert JolpicaClient._page_item_count("2024/1/laps/", pages) == 3


def test_pitstop_pagination_counts_nested_records():
    pages = [
        {"PitStops": [{"driverId": "a", "stop": "1"}]},
        {"PitStops": [
            {"driverId": "b", "stop": "1"},
            {"driverId": "c", "stop": "1"},
        ]},
    ]
    assert JolpicaClient._page_item_count("2024/1/pitstops/", pages) == 3


def test_results_pages_merge_into_one_race_without_losing_rows():
    pages = [
        _race_fragment("Results", [{"Driver": {"driverId": "norris"}}]),
        _race_fragment("Results", [
            {"Driver": {"driverId": "verstappen"}},
            {"Driver": {"driverId": "leclerc"}},
        ]),
    ]
    merged = JolpicaClient._merge_race_pages("2024/results/", pages)
    assert len(merged) == 1
    assert [r["Driver"]["driverId"] for r in merged[0]["Results"]] == [
        "norris", "verstappen", "leclerc"
    ]


def test_qualifying_pages_merge_split_driver_records():
    pages = [
        _race_fragment("QualifyingResults", [
            {"Driver": {"driverId": "norris"}}
        ]),
        _race_fragment("QualifyingResults", [
            {"Driver": {"driverId": "verstappen"}}
        ]),
    ]
    merged = JolpicaClient._merge_race_pages("2024/qualifying/", pages)
    assert len(merged) == 1
    assert len(merged[0]["QualifyingResults"]) == 2


def test_duplicate_result_driver_is_rejected():
    pages = [
        _race_fragment("Results", [{"Driver": {"driverId": "norris"}}]),
        _race_fragment("Results", [{"Driver": {"driverId": "norris"}}]),
    ]
    with pytest.raises(ValueError, match="Duplicate Results driver"):
        JolpicaClient._merge_race_pages("2024/results/", pages)


def test_conflicting_event_metadata_is_rejected():
    first = _race_fragment("Results", [{"Driver": {"driverId": "norris"}}])
    second = _race_fragment("Results", [{"Driver": {"driverId": "piastri"}}])
    second["date"] = "2024-05-06"
    with pytest.raises(ValueError, match="Conflicting Jolpica event metadata"):
        JolpicaClient._merge_race_pages("2024/results/", [first, second])


def test_event_fragments_require_season_and_round():
    fragment = _race_fragment("Results", [{"Driver": {"driverId": "norris"}}])
    del fragment["season"]
    with pytest.raises(ValueError, match="missing season/round"):
        JolpicaClient._merge_race_pages("2024/results/", [fragment])


def test_lap_pages_merge_distinct_driver_timings():
    first = {
        "season": "2024", "round": "1", "raceName": "Bahrain Grand Prix",
        "Laps": [{"number": "1", "Timings": [{"driverId": "a", "time": "1:30.0"}]}],
    }
    second = {
        "season": "2024", "round": "1", "raceName": "Bahrain Grand Prix",
        "Laps": [
            {"number": "1", "Timings": [{"driverId": "b", "time": "1:31.0"}]},
            {"number": "2", "Timings": [{"driverId": "a", "time": "1:32.0"}]},
        ],
    }
    merged = JolpicaClient._merge_race_pages("2024/1/laps/", [first, second])
    assert len(merged[0]["Laps"]) == 2
    assert {
        timing["driverId"] for timing in merged[0]["Laps"][0]["Timings"]
    } == {"a", "b"}


def test_duplicate_lap_timing_is_rejected():
    first = {
        "season": "2024", "round": "1", "raceName": "Bahrain Grand Prix",
        "Laps": [{"number": "1", "Timings": [{"driverId": "a"}]}],
    }
    second = {
        "season": "2024", "round": "1", "raceName": "Bahrain Grand Prix",
        "Laps": [{"number": "1", "Timings": [{"driverId": "a"}]}],
    }
    with pytest.raises(ValueError, match="Duplicate lap timing"):
        JolpicaClient._merge_race_pages("2024/1/laps/", [first, second])


def test_duplicate_pitstop_is_rejected():
    record = {"driverId": "a", "stop": "1", "lap": "12"}
    first = {
        "season": "2024", "round": "1", "raceName": "Bahrain Grand Prix",
        "PitStops": [record],
    }
    second = {
        "season": "2024", "round": "1", "raceName": "Bahrain Grand Prix",
        "PitStops": [record],
    }
    with pytest.raises(ValueError, match="Duplicate pit-stop"):
        JolpicaClient._merge_race_pages("2024/1/pitstops/", [first, second])



def test_get_all_preserves_provider_total_and_records_page_audit(monkeypatch):
    from unittest.mock import Mock

    from f1_predict.data_sources import jolpica

    class DummyHttpClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(jolpica.httpx, "Client", lambda **kwargs: DummyHttpClient())
    client = JolpicaClient(request_delay_seconds=0)
    calls = []

    def fake_get_json(self, http_client, path, *, limit=100, offset=0):
        calls.append((path, limit, offset))
        record = {"Driver": {"driverId": f"driver-{offset}"}}
        return {
            "MRData": {
                "total": "2",
                "limit": str(limit),
                "offset": str(offset),
                "RaceTable": {
                    "Races": [_race_fragment("Results", [record])]
                },
            }
        }

    monkeypatch.setattr(JolpicaClient, "_get_json", fake_get_json)
    payload = client._get_all("2024/results/")

    assert calls == [
        ("2024/results/", 100, 0),
        ("2024/results/", 100, 1),
    ]
    assert payload["MRData"]["total"] == "2"
    assert payload["MRData"]["limit"] == "100"
    assert payload["MRData"]["offset"] == "0"
    assert len(payload["MRData"]["RaceTable"]["Races"]) == 1
    assert len(payload["MRData"]["RaceTable"]["Races"][0]["Results"]) == 2
    audit = payload["F1PredictIngestion"]["pagination"]
    assert audit["provider_total_records"] == 2
    assert audit["retrieved_records"] == 2
    assert audit["page_count"] == 2


def test_get_all_rejects_provider_total_changes_between_pages(monkeypatch):
    from f1_predict.data_sources import jolpica

    class DummyHttpClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(jolpica.httpx, "Client", lambda **kwargs: DummyHttpClient())
    client = JolpicaClient(request_delay_seconds=0)
    payloads = iter([
        {
            "MRData": {
                "total": "2",
                "RaceTable": {
                    "Races": [_race_fragment("Results", [
                        {"Driver": {"driverId": "a"}}
                    ])]
                },
            }
        },
        {
            "MRData": {
                "total": "3",
                "RaceTable": {
                    "Races": [_race_fragment("Results", [
                        {"Driver": {"driverId": "b"}}
                    ])]
                },
            }
        },
    ])
    monkeypatch.setattr(
        JolpicaClient, "_get_json",
        lambda self, *args, **kwargs: next(payloads),
    )

    with pytest.raises(ValueError, match="total changed across pages"):
        client._get_all("2024/results/")
