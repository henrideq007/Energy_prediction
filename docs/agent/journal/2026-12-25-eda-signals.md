# 2026-12-25 — Ablation of the signals suggested by the EDA

Interactive, started by Henri. Branch `claude/project-thread-02a6bp`.

- **What changed:** opt-in families `gas_load` and `gas_regime` (`features.py`, `config.yaml`); `ablation.py` can test a default
  column by removing it (`base-<column>`); `run_ablation.py --out` writes to a separate folder. The default features are unchanged.
- **Results:** `reports/ablation_signals/README.md`. Nothing to adopt.
- **Reviewer verdict:** code, signs, leakage and figures correct; one wrong sentence on the gas data and three wording points, fixed.
- **Not done:** no Notion or Drive update, no new decision.
