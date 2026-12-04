# Temporal Event Predictor (`TEP-Audit` & `SynthFleet-72`)

Programmatic decision-time filtration verification (`TEP-Audit`) and open-source 72-unit spatiotemporal early-warning benchmark (`SynthFleet-72`), accompanying the `cs.LG` paper:

> **Automated Machine Learning for Time-Series Early Warning Systems: Separating Signal from Mirage Alarms**  
> Frederick von Rönge (2026)  
> arXiv: [2612.02739](https://arxiv.org/abs/2612.02739) | DOI: [10.48550/arXiv.2612.02739](https://doi.org/10.48550/arXiv.2612.02739) | ORCID: [0009-0001-5768-2140](https://orcid.org/0009-0001-5768-2140)

## Overview

Chronological train-test splits (`t <= t_split` vs. `t > t_split`) do not prevent decision-time measurability violations when multi-table operational pipelines join census ledgers, reactive intervention logs, exogenous telemetry, and spatial neighbor summaries across iterative or automated ML search loops.

- **`tep_audit.py`**: Schema-agnostic, pure `numpy`/`pandas` 4-stage verification gate checking final feature matrices directly before model fitting:
  1. **Stage 1:** Vectorized BLAS multi-offset state, closeout, and intervention screening (`exact`, per-unit log-ratio multiple, and Pearson correlation).
  2. **Stage 2:** Deseasonalized `(unit, period-of-cycle)` environmental anomaly screening (exempting static historical climatologies).
  3. **Stage 3:** Quiet-prior sparse shock support-containment (`precision >= 0.95`, `lift >= 3.5x`) and temporal innovation-jump correlation.
  4. **Stage 4:** Raw-table future-cutoff perturbation invariance (catching subtle continuous blends such as `0.95 N_{t-1} + 0.05 N_t`).
- **`synthfleet_benchmark.py`**: Reproducible 72-site, 340-week (`18,426` stocked unit-week) spatiotemporal coastal panel with toggleable Pathologies P1-P7 (`6/6` planted leaks caught, `0/43` false positives on clean features, ~20 seconds on CPU).

## Quickstart

```bash
pip install numpy pandas scikit-learn xgboost lightgbm catboost torch
python synthfleet_benchmark.py
```

## Citation

```bibtex
@article{vonronge2026mirage,
  title   = {Automated Machine Learning for Time-Series Early Warning Systems: Separating Signal from Mirage Alarms},
  author  = {von R{\"o}nge, Frederick},
  journal = {arXiv preprint arXiv:2612.02739},
  doi     = {10.48550/arXiv.2612.02739},
  year    = {2026}
}
```

## License

MIT License. Zero proprietary farm data or external schemas are included in this repository.
