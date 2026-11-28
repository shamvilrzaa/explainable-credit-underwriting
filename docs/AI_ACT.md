# EU AI Act: requirements mapping

Credit scoring and creditworthiness assessment of natural persons is a high-risk use case under the EU AI Act (Regulation (EU) 2024/1689, Annex III, point 5(b)). This document maps the requirements for high-risk systems to what Klarlend implements, and lists what a lender would still need before going live.

This is a technical mapping for a portfolio project, not legal advice.

## Provider requirements (Chapter III, Section 2)

| Article | Requirement | In Klarlend | Open before production |
|---|---|---|---|
| Art. 9 | Risk management system across the lifecycle | Known risks and limitations in the [model card](MODEL_CARD.md); fairness thresholds that flag issues automatically | A documented risk register owned by model risk management, reviewed on each model change |
| Art. 10 | Data and data governance: relevant, representative data, examination for bias | Single schema (`data/schema.py`), protected attributes excluded from inputs, fairness audit by gender and age, synthetic data for tests so no personal data is in the repository | Representativeness check against the lender's own applicant population; data lineage for production sources |
| Art. 11, Annex IV | Technical documentation | Model card generated from the actual evaluation artifacts (`make report`); this mapping; architecture in the README | Full Annex IV dossier, including validation report and change history of the model |
| Art. 12 | Record-keeping: automatic logging of events | Every API response carries the model version; underwriter decisions and overrides are logged with reviewer and rationale; policy changes are logged with approver and reason | Central, tamper-evident log storage with a defined retention period |
| Art. 13 | Transparency and information for deployers | Reason codes for every referred or declined application; model card with intended use, out-of-scope uses and limitations; monitoring page in the console | Instructions for use written for the lender's operations team |
| Art. 14 | Human oversight | Three-way policy: uncertain applications go to an underwriter; underwriters can override any recommendation; thresholds are set by people and changes require approval | Training for underwriters; monitoring of override rates to detect automation bias |
| Art. 15 | Accuracy, robustness, cybersecurity | Gini, KS, Brier and calibration on a hold-out set; monotonic constraints verified by tests; strict input validation in the API (unknown fields and out-of-range values rejected); container runs as a non-root user | Out-of-time validation, drift monitoring, authentication and rate limiting on the API, penetration testing |

## Deployer obligations

| Article | Obligation | Support in Klarlend |
|---|---|---|
| Art. 26 | Use according to instructions, human oversight by competent staff, monitoring, keeping logs | Review console, review log, policy history, monitoring page |
| Art. 27 | Fundamental rights impact assessment before first use (applies to creditworthiness assessment) | Fairness audit and model card provide inputs; the assessment itself is the lender's responsibility |
| Art. 86 | Right of affected persons to an explanation of an individual decision | Reason codes per application, available in the console, the API and batch scoring |

## Related obligations outside the AI Act

- **GDPR Art. 22** (automated individual decisions): the referral band and the override workflow ensure that a human can review any decision.
- **GDPR Art. 25** (data protection by design): the API rejects gender and age as inputs, so protected attributes cannot reach the model.
- **Consumer credit rules** require a creditworthiness assessment and, where an application is rejected based on a database search, informing the applicant. The reason codes support this.
