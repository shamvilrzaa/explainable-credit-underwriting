from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from string import Template

import pandas as pd

from credit_underwriting import __version__
from credit_underwriting.api.settings import Settings
from credit_underwriting.data import TARGET, load_applications
from credit_underwriting.data.schema import FEATURE_NAMES, FEATURES

DIRECTIONS = {1: "risk increases", -1: "risk decreases", 0: "unconstrained"}
TEMPLATE = Path(__file__).parent / "templates" / "model_card.md"


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _performance(comparison: pd.DataFrame) -> str:
    names = {"scorecard": "Logistic scorecard", "gbm": "LightGBM, monotonic (deployed)"}
    rows = [
        [names.get(model, model), f"{r.gini:.3f}", f"{r.auc:.3f}", f"{r.ks:.3f}", f"{r.brier:.4f}"]
        for model, r in comparison.iterrows()
    ]
    return _table(["Model", "Gini", "AUC", "KS", "Brier"], rows)


def _calibration(calibration: pd.DataFrame) -> str:
    rows = [
        [str(bucket), _pct(r.predicted_pd), _pct(r.observed_default_rate), str(int(r.n))]
        for bucket, r in calibration.iterrows()
    ]
    return _table(["Risk decile", "Predicted PD", "Observed default rate", "Applications"], rows)


def _fairness(fairness: dict) -> str:
    sections = []
    for attribute, result in fairness.items():
        rows = [
            [
                group,
                f"{m['n']:,}",
                _pct(m["default_rate"]),
                _pct(m["mean_predicted_pd"]),
                _pct(m["approval_rate"]),
                f"{m['approval_ratio']:.2f}",
            ]
            for group, m in result["table"].items()
        ]
        issues = result["issues"] or ["No issues above the audit thresholds."]
        sections.append(
            f"**{attribute.replace('_', ' ').capitalize()}**\n\n"
            + _table(
                ["Group", "n", "Default rate", "Predicted PD", "Approval rate", "Approval ratio"],
                rows,
            )
            + "\n\n"
            + "\n".join(f"- {issue}" for issue in issues)
        )
    return "\n\n".join(sections)


def build_model_card(artifacts: Path, data_path: Path | None = None) -> str:
    data = load_applications(data_path)
    settings = Settings.from_env()
    model_file = artifacts / "gbm.joblib"
    version = hashlib.sha256(model_file.read_bytes()).hexdigest()[:12]
    comparison = pd.read_csv(artifacts / "comparison.csv", index_col=0)
    calibration = pd.read_csv(artifacts / "gbm_calibration.csv", index_col=0)
    fairness = json.loads((artifacts / "fairness.json").read_text())
    decisions = json.loads((artifacts / "decisions_summary.json").read_text())
    importance = pd.read_csv(artifacts / "gbm_feature_importance.csv", index_col=0)["gain"]

    outcomes = decisions["outcomes"]
    total = sum(outcomes.values())
    outcome_rows = [
        [label, f"{outcomes.get(key, 0):,}", _pct(outcomes.get(key, 0) / total)]
        for key, label in [("approve", "Approve"), ("refer", "Refer"), ("decline", "Decline")]
    ]
    reason_rows = [[r, f"{n:,}"] for r, n in decisions["top_primary_decline_reasons"].items()]
    feature_rows = [
        [
            FEATURE_NAMES[f],
            f"`{f}`",
            DIRECTIONS[FEATURES[f]],
            _pct(importance[f] / importance.sum()),
        ]
        for f in FEATURES
    ]
    synthetic = data.attrs.get("source", "").startswith("Synthetic")
    data_note = (
        "\n> These results are based on synthetic data. Regenerate this card after training on "
        "the Home Credit data with `make report`.\n"
        if synthetic
        else ""
    )

    values = {
        "version": version,
        "software_version": __version__,
        "generated": date.today().isoformat(),
        "data_source": data.attrs.get("source", "unknown"),
        "approve_below": _pct(settings.approve_below),
        "decline_above": _pct(settings.decline_above),
        "data_note": data_note,
        "n_applications": f"{len(data):,}",
        "default_rate": _pct(data[TARGET].mean()),
        "features": _table(["Feature", "Column", "Constraint", "Share of gain"], feature_rows),
        "performance": _performance(comparison),
        "calibration": _calibration(calibration),
        "outcomes": _table(["Outcome", "Applications", "Share"], outcome_rows),
        "reasons": _table(["Reason", "Declines"], reason_rows),
        "fairness": _fairness(fairness),
    }
    return Template(TEMPLATE.read_text()).substitute(values)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the model card from report artifacts.")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("docs/MODEL_CARD.md"))
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build_model_card(args.artifacts, args.data))
    print(f"Model card written to {args.output}")


if __name__ == "__main__":
    main()
