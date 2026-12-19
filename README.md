# Erroneous Negative Edge Placement in Constrained Spectral Clustering

Code and result files for the experiments on erroneous cannot-link (negative-edge) placement in constrained spectral clustering.

Author: Chien-Hsing Chen, Department of Information Management, Ling Tung University, Taichung, Taiwan.

## Layout

- `scripts/` — experiment scripts.
- `results/` — result files produced by the scripts (CSV / JSONL) and the three figures.
- `data/` — where each dataset comes from and how it is preprocessed (datasets are not redistributed).
- `requirements.txt` — Python packages.

## Setup

```
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

No GPU is required. The largest runs (n = 100,000 anchor graphs) fit in under 4 GB of RAM.

## Self-contained scripts (run from the repository root)

These two scripts download their datasets from OpenML on first use (cached under `./data_cache/`), need no path edits, and resume if interrupted.

| Script | What it computes | Output |
|---|---|---|
| `scripts/matched_rewiring.py` | Matched rewiring control: Near-b vs. Rand-DP with the correct edges shared by both arms and every node's error in/out-degree and symmetrized negative degree identical (asserted before each solve); 11 datasets x 5 seeds x precision {0.7, 0.9} x 12 couplings, 2,640 exact eigensolves. `--smoke` runs Seeds and Sonar with 2 seeds. | `results/matched_rewiring/results_dp_strict_v1.jsonl` (`type=run`: ARI per dataset/seed/precision/arm/coupling; `type=degcheck`: degree assertions) |
| `scripts/certificate_rates.py` | Statistics of the label-free subspace certificate on the original factorial constraint sets (rebuilt with the same seeds): whether h_{K+1} < mu_{N+1}, whether the computable separation is positive, the bound values, and an exact-subspace check on the datasets with n <= 1,500. | `results/certificate/results_cert_rate_v1.jsonl` |

## Other scripts

The remaining scripts were run in a fixed directory layout. Each has path constants near the top (`PREP`, `OUT`, `V1`, ...) that now point under `./work/`; set them to your own locations before running. `locon_validate.py` must be in the same directory as the scripts that import it (`flip_pred_*.py`, `conc_exp_v1.py`, `hyp_check.py`, `near_excl_v1.py`); `flip_pred_v3_dp.py` imports `anchor_graph_experiments.py` from the same directory.

| Script | What it computes | Output |
|---|---|---|
| `flip_pred_v1.py` | Placement factorial on 11 datasets: Near-a / Near-b / Rand x 5 seeds x precision {0.7, 0.9} x 12 couplings, with K+30 and K+100 band models | `results/flip_pred_v1_11datasets_all_runs.csv`, `results/flip_pred_v1_flip_points.csv` |
| `conc_exp_v1.py` | Node-concentration control (concentrated vs. spread errors) | `results/conc_vs_rand_11datasets_all_runs.csv` |
| `obs_linear_v3.py` | Band-model fidelity and threshold prediction | `results/linear_window_small_mid_vs_full.csv` |
| `flip_pred_v2_indicator.py` | Label-free indicators (negative result) | `results/indicators/`, `results/results_v3_quality.csv`, `results/indicator_vs_clm_per_dataset.csv` |
| `flip_pred_v3_dp.py` | Non-matched degree control (error-degree sequence matched, correct edges drawn independently per arm), K+30 band ARI, timing | `results/degree_control/`, `results/band_timing_v1.json` |
| `near_excl_v1.py` | Near-x placement (nearest same-class points that are not positive-graph neighbours) | `results/near_x/` |
| `hyp_check.py` | Band-hypothesis check (h_K vs. mu_{N+1}) | `results/band_checks/` |
| `run_citation_lcc.py` | Fragmented citation graphs and largest-connected-component repair | `results/citation_lcc_*.csv`, `results/anchor_v3_cora_citeseer_all_runs.csv` |
| `ablation_core.py`, `ablation_real.py`, `ablation_lib.py`, `locon_validate.py` | Filter ablations (SepGate, PathGuard, votes-only generator) | `results/locon_*.csv` |
| `anchor_graph_experiments.py`, `cifar_feat_v1.py` | Anchor-graph experiments at n = 60k–100k (MNIST, Fashion-MNIST, CIFAR-10, Covertype, KDD99) with SPONGE_sym and Flexible CSP baselines | `results/anchor_v3_*.csv` |
| `real_cons_v1.py`, `real_cons_c100n_v1.py` | Constraints derived from noisy human class labels (CIFAR-10N, CIFAR-100N coarse) | `results/real_constraints_cifar10n_all_runs.csv`, `results/c100n/` |
| `all_correct_control.py` | All-correct (precision 1) control | `results/controls/all_pi1_v1.csv` |
| `sepgate_vs_filter.py` | SepGate vs. consistency-filter head-to-head | `results/controls/all_zhufilt_v1.csv` |

## Operators

The 11-dataset experiments use M(λ) = L⁺ + λ(I + N) with N the normalized adjacency of the negative graph; the anchor-graph experiments use the un-normalized Q = D⁻ + A⁻, so coupling values are not interchangeable between the two.

## License

The code and result files are released for non-commercial academic research and educational use only (see `LICENSE`). Commercial use requires prior written permission from the author. Datasets remain under their own terms.
