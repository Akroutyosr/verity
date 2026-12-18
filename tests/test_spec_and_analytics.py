import pytest
from pydantic import ValidationError

from verity.analytics.period import compare_periods
from verity.dashboard.spec import DashboardSpec


def test_compare_periods():
    c = compare_periods(80, 100)
    assert c.abs_change == -20 and c.pct_change == -20
    assert compare_periods(5, 0).pct_change is None


def _spec(evidence):
    return {
        "title": "t", "headline": "h",
        "panels": [{"id": 1, "type": "line", "title": "x"}],
        "insights": [{"text": "i", "evidence_panel_ids": evidence, "confidence": "low"}],
    }


def test_spec_accepts_valid_evidence():
    DashboardSpec.model_validate(_spec([1]))


def test_spec_rejects_unknown_evidence_and_too_many_panels():
    with pytest.raises(ValidationError):
        DashboardSpec.model_validate(_spec([9]))
    s = _spec([1])
    s["panels"] = [{"id": i, "type": "bar", "title": "x"} for i in range(6)]
    with pytest.raises(ValidationError):
        DashboardSpec.model_validate(s)
