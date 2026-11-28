import pytest

from credit_underwriting.compare import compare
from credit_underwriting.explain_report import explain_report
from credit_underwriting.fairness_report import fairness_report
from credit_underwriting.model_card import build_model_card


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("report")
    out, figures, missing = root / "artifacts", root / "figures", root / "missing.csv"
    compare(missing, out, figures)
    explain_report(out / "gbm.joblib", missing, out, figures)
    fairness_report(out / "gbm.joblib", missing, out, figures)
    return out, missing


def test_model_card_contains_all_sections(artifacts, monkeypatch, tmp_path):
    out, missing = artifacts
    monkeypatch.setenv("POLICY_PATH", str(tmp_path / "policy.json"))
    card = build_model_card(out, missing)

    for section in [
        "## Intended use",
        "## Data",
        "## Performance (test set)",
        "## Calibration",
        "## Fairness",
        "## Limitations",
        "## Monitoring",
    ]:
        assert section in card
    assert "LightGBM, monotonic (deployed)" in card
    assert "synthetic data" in card
    assert "Bureau score (mean)" in card
