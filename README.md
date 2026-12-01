# Instacart Real-Time Item Availability: Probabilistic Inventory Forecasting at Scale

A production-oriented probabilistic item availability forecasting system built around a hierarchical **G-T-R (General → Trending → Real-Time)** architecture, designed for massive catalog sparsity, calibrated probability outputs, and multi-layered explainability.

---

## Business Context

In grocery e-commerce, item availability is observed stochastically: a shopper scan (`found` / `not_found`) reveals shelf state at a point in time, while the absence of a signal does not imply an item is out of stock. A single `SKU` across different stores represents distinct availability problems, compounding catalog sparsity.

This project implements:
1. **General (G) Baseline**: Deterministic hierarchical empirical Bayes estimate searching outward (`store 7d` → `area 30d` → `national 180d` → `category prior`) until sample size $K=15$ is reached, solving cold-start for tail items.
2. **Trending (T) Layer**: Regularized XGBoost monotonically anchored on `p_G`, trained on trailing found-rate deviations (`12h`, `3d`, `7d`, `14d`, `30d`), category supply-chain shortages, holidays, local events, and weather.
3. **Real-Time (R) Signal-Fusion Layer**: Post-hoc fusion of fresh shopper signals modulated by a learned per-category **restocking-time CDF**, plus isotonic probability calibration on a held-out temporal slice.
4. **Stratified Serving**: Refreshes `head` items hourly with Real-Time fusion, `torso` items daily + event-triggered, and `tail` items daily on G+T only (**71.58% compute reduction**).
5. **Explainable AI & Storytelling**:
   - **G-T-R layer decomposition** ($p_G$, $\Delta_T$, $\Delta_R$, confidence score, operational action) before within-Trending exact TreeSHAP.
   - **100 audited tail-item explanations** and **streaming SHAP rank-stability** monitoring.
   - **Storytelling stack**: `Shapash` operations explorer, `Narrashap`-style offline executive narratives, `xains`-style faithfulness grading (`grade_extraction`), `PyNarrative`/Altair quarterly partner deck, and `Dstory`-style vetted-claim HTML audit report.
   - **Non-technical stakeholder notebook**: [`executive_availability_report.ipynb`](executive_availability_report.ipynb) with pre-rendered charts and plain-English summaries.

---

## Verified Results

| Segment | Layer | Brier Score ↓ | ECE ↓ | PR-AUC ↑ |
|---|---|---:|---:|---:|
| **Overall** (`n=55,825`) | General (`G`) | 0.20814 | 0.02132 | 0.79080 |
| **Overall** (`n=55,825`) | + Trending (`GT_cal`) | 0.19647 | 0.00703 | 0.81126 |
| **Overall** (`n=55,825`) | **+ Real-Time (`GTR_full`)** | **0.16467** | **0.00594** | **0.86161** |
| **Cold-Start Tail** (`n=6,575`) | **+ Real-Time (`GTR_full`)** | **0.16081** | **0.00959** | **0.87120** |

### Online A/B Simulation (Real-Time G-T-R vs. Legacy Batch)
- **Shopper Wasted-Trip Rate**: `17.11%` → **`11.62%`**
- **Replacement Acceptance Rate**: `59.79%` → **`65.42%`**
- **OOS Order Cancellation Rate**: `18.11%` → **`14.70%`**

### Monitoring Contract & Reliability
- All 6 automated monitoring checks pass (`OK`): Brier relative change `+0.6%`, Head/Torso/Tail ECE (`0.0286` / `0.0245` / `0.0464`), Real-Time override rate `16.50%`, and `xains` narrative faithfulness **`0.9979`**.
- Streaming SHAP stability (Head items): mean Spearman $\rho = 0.8389$ across `2,814` transitions.

---

## Repository Structure

```text
├── executive_availability_report.ipynb   # Pre-rendered report for non-technical stakeholders
├── pyproject.toml                        # Dependencies & pytest configuration
├── run_pipeline.py                       # End-to-end training, evaluation, XAI & report CLI
├── src/
│   ├── config.py                         # Thresholds, categories, and feature definitions
│   ├── data/
│   │   ├── synthetic_generator.py        # Sparse multi-store signal & restock generator
│   │   └── splits.py                     # Temporal + 12% cold-start item-store holdout
│   ├── features/
│   │   └── engineering.py                # Trending deviation features & RT signal state
│   ├── models/
│   │   ├── general_baseline.py           # Deterministic empirical Bayes (G)
│   │   ├── trending_model.py             # Monotone XGBoost anchored on p_G (T)
│   │   ├── calibration.py                # Isotonic & Platt probability calibration
│   │   └── realtime_fusion.py            # Restocking CDF & post-hoc signal fusion (R)
│   ├── serving/
│   │   └── stratified_scorer.py          # Head/Torso/Tail compute-savings analyzer
│   ├── evaluation/
│   │   ├── metrics.py                    # Brier, ECE, PR-AUC, tier reliability plots
│   │   └── ab_simulation.py              # Online A/B business outcome simulation
│   ├── xai/
│   │   └── decomposer.py                 # G-T-R decomposition, TreeSHAP, tail audit, stability
│   ├── storytelling/
│   │   ├── shapash_explorer.py           # Shapash operations explorer HTML
│   │   ├── narrashap_reporter.py         # Offline plain-language category reports
│   │   ├── xains_auditor.py              # Automated narrative faithfulness grader
│   │   ├── pynarrative_deck.py           # Scrollytelling quarterly partner HTML deck
│   │   └── dstory_report.py              # Self-contained vetted-claims audit HTML
│   ├── monitoring/
│   │   └── monitor.py                    # 4-rule production monitoring contract
│   └── pipeline.py                       # Full pipeline orchestrator
└── tests/
    └── test_gtr_pipeline.py              # Unit & integration tests
```

---

## Quickstart

```bash
# 1. Create virtual environment and install dependencies
python3 -m venv .venv
.venv/bin/pip install -e ".[storytelling,dev]"

# 2. Run the full G-T-R pipeline (generates artifacts/ and reports/)
MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python run_pipeline.py

# 3. Run the test suite
.venv/bin/pytest -v
```
