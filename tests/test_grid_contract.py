import pandas as pd
import pytest

from f1_predict.ingestion.grid_contract import normalize_fia_starting_grid


def _record(**overrides):
    row = {
        "season": 2024,
        "round": 1,
        "driver_id": "hamilton",
        "constructor_id": "mercedes",
        "grid_position": 1,
        "start_type": "grid",
        "car_number_raw": "44",
        "driver_name_raw": "Lewis Hamilton",
        "constructor_name_raw": "Mercedes",
        "penalty_text": "",
        "source_document_id": "FIA-2024-001",
        "source_url": "https://fia.example/final-grid.pdf",
        "document_published_at": "2024-03-02T18:00:00Z",
    }
    row.update(overrides)
    return row


def _normalize(records):
    return normalize_fia_starting_grid(
        records,
        season=2024,
        expected_events={(2024, 1)},
        known_drivers={"hamilton", "russell"},
        known_constructors={"mercedes"},
    )


def test_fia_grid_preserves_numbered_and_pit_lane_population():
    frame = _normalize([
        _record(),
        _record(
            driver_id="russell",
            grid_position=None,
            start_type="pit_lane",
            car_number_raw="63",
            driver_name_raw="George Russell",
        ),
    ])
    assert frame["driver_id"].tolist() == ["hamilton", "russell"]
    assert frame["grid"].dtype == "Int64"
    assert frame.loc[0, "grid"] == 1
    assert pd.isna(frame.loc[1, "grid"])
    assert frame["start_type"].tolist() == ["grid", "pit_lane"]


def test_fia_grid_excludes_withdrawn_driver_from_eligible_population():
    frame = _normalize([
        _record(),
        _record(
            driver_id="russell",
            grid_position=None,
            start_type="withdrawn",
            car_number_raw="63",
            driver_name_raw="George Russell",
        ),
    ])
    assert frame["driver_id"].tolist() == ["hamilton"]


def test_fia_grid_rejects_unknown_driver_identity():
    with pytest.raises(ValueError, match="Unresolved FIA driver identity"):
        _normalize([_record(driver_id="unknown")])


def test_fia_grid_rejects_pit_lane_with_numbered_position():
    with pytest.raises(ValueError, match="must have null grid_position"):
        _normalize([_record(start_type="pit_lane")])


def test_fia_grid_rejects_duplicate_positions():
    with pytest.raises(ValueError, match="Duplicate FIA grid position"):
        _normalize([
            _record(),
            _record(driver_id="russell", driver_name_raw="George Russell"),
        ])


def test_fia_grid_rejects_mixed_revisions_for_one_race():
    with pytest.raises(ValueError, match="Mixed FIA final-grid documents"):
        _normalize([
            _record(),
            _record(
                driver_id="russell",
                driver_name_raw="George Russell",
                grid_position=2,
                source_document_id="FIA-2024-002",
            ),
        ])


def test_fia_grid_rejects_incomplete_event_coverage():
    with pytest.raises(ValueError, match="event coverage mismatch"):
        normalize_fia_starting_grid(
            [_record()],
            season=2024,
            expected_events={(2024, 1), (2024, 2)},
            known_drivers={"hamilton"},
            known_constructors={"mercedes"},
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("driver_name_raw", "   ", "Empty raw FIA identity field"),
        ("constructor_name_raw", "", "Empty raw FIA identity field"),
        ("car_number_raw", None, "Empty raw FIA identity field"),
        ("source_url", "https://", "Incomplete FIA document provenance"),
        ("document_published_at", "not-a-date", "Invalid FIA document publication timestamp"),
        ("document_published_at", "2024-03-02T18:00:00", "must include timezone"),
        ("grid_position", True, "Invalid FIA grid position"),
    ],
)
def test_fia_grid_rejects_invalid_raw_identity_and_provenance(field, value, message):
    with pytest.raises(ValueError, match=message):
        _normalize([_record(**{field: value})])
