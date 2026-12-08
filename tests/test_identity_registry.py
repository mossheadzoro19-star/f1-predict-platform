import pytest

from f1_predict.ingestion.identity_registry import IdentityRegistry, validate_registry


def _row(**overrides):
    row = {
        "entity_type": "driver",
        "canonical_id": "hamilton",
        "season": 2025,
        "raw_name": "Lewis Hamilton",
        "source_system": "fia",
        "source_record_id": "doc-42-row-1",
        "source_url": "https://www.fia.com/document/42",
        "review_status": "accepted",
        "reviewed_by": "reviewer",
    }
    return {**row, **overrides}


def test_registry_resolves_accepted_alias_exactly_by_season():
    registry = IdentityRegistry([_row()], {"hamilton"}, {"ferrari"})
    assert registry.resolve("driver", 2025, "  LEWIS   HAMILTON ") == "hamilton"
    assert registry.resolve("driver", 2024, "Lewis Hamilton") is None
    assert registry.resolve("driver", 2025, "Lewis-Hamilton") is None


def test_registry_does_not_resolve_pending_alias():
    registry = IdentityRegistry([_row(review_status="pending", reviewed_by=None)], {"hamilton"}, {"ferrari"})
    assert registry.resolve("driver", 2025, "Lewis Hamilton") is None


def test_registry_rejects_unknown_canonical_identity():
    with pytest.raises(ValueError, match="Unknown driver canonical_id"):
        validate_registry([_row(canonical_id="not-a-driver")], {"hamilton"}, {"ferrari"})


def test_registry_rejects_ambiguous_alias():
    rows = [_row(), _row(canonical_id="alonso")]
    with pytest.raises(ValueError, match="Ambiguous alias"):
        validate_registry(rows, {"hamilton", "alonso"}, {"ferrari"})


def test_registry_rejects_unreviewed_or_insecure_provenance():
    with pytest.raises(ValueError, match="HTTPS"):
        validate_registry([_row(source_url="http://fia.com/doc")], {"hamilton"}, {"ferrari"})


def test_registry_rejects_accepted_alias_without_reviewer():
    with pytest.raises(ValueError, match="requires reviewed_by"):
        validate_registry([_row(reviewed_by=None)], {"hamilton"}, {"ferrari"})
