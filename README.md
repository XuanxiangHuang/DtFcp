# DtFcp: Feature Criticality in Decision Trees

Code for **Quantifying Feature Criticality in Decision Trees: Complexity and Algorithms**, accepted at **AAAI 2027**.

DtFcp computes exact feature criticality probabilities for a fitted scikit-learn decision tree and a particular prediction. A feature subset is sufficient if fixing those features to their values in the explained instance guarantees the same prediction. A feature is critical within a sufficient subset if removing it makes that subset insufficient.

We consider two probabilities over feature subsets containing the target feature:

- **CP_U**: sample a subset uniformly.
- **CP_S**: sample a subset size uniformly, then sample a subset of that size uniformly. This is the Shapley value of the weak abductive explanation (WAXp) game.

Both probabilities are computed exactly by counting, rather than estimated by sampling. The implementation provides two CNF encodings:

| Method | Encoding | Module |
| --- | --- | --- |
| ENC1 | Encodes reachability in two copies of the decision tree | `enc_tree_mc.py` |
| ENC2 | Encodes hitting-set constraints over reduced disagreement-set families | `enc_dsets_mc.py` |

Each disagreement set is a weak contrastive explanation (WCXp): changing only features in that set can change the prediction.

Both methods use ordinary model counting for CP_U and projected model counting with cardinality constraints for CP_S.

## Installation

```bash
git clone https://github.com/XuanxiangHuang/DtFcp.git
cd DtFcp
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The requirements include `pypblib`, which may require a C++ compiler and Python development headers.

The methods call [GANAK](https://github.com/meelgroup/ganak) as an external executable. The supplied `tools/ganak` binary is for Intel macOS (x86-64); check that it runs on your system:

```bash
chmod +x tools/ganak
./tools/ganak --help
```

If the supplied binary is incompatible with your operating system or architecture, obtain a compatible build from the [GANAK releases](https://github.com/meelgroup/ganak/releases) or build it from source. Replace `tools/ganak` or pass its path as `ganak_bin`. The wrapper uses `--mode 0 --prob 0` and requires support for ordinary and projected model counting.

## Training on PMLB datasets

```bash
python train_models.py
```

The training script loads datasets through PMLB and caches them in `local_pmlb_data/`. Internet access is needed for datasets that are not yet cached.

By default, `USE_DEBUG = True` in `train_models.py` selects `DEBUG_DATASETS` from `config.py`. Set it to `False` to use `DATASETS`. Dataset lists, the train/test split, random seed, and tree parameters are configured in `config.py`.

Trained models are saved to `models/{dataset}_dt.joblib`. Tree statistics are appended to `results/debug_tree_stats.csv` or `results/tree_stats.csv`, depending on the training mode.

The training script does not run criticality queries or recreate the paper's tables. Use the CP_U and CP_S functions in `enc_tree_mc.py` or `enc_dsets_mc.py` to compute a probability for an instance-feature pair.

## Files

| File | Purpose |
| --- | --- |
| `enc_tree_mc.py` | ENC1 and its CP_U and CP_S functions |
| `enc_dsets_mc.py` | ENC2 and its CP_U and CP_S functions |
| `dt_utils.py` | Tree traversal, input validation, and disagreement-set extraction |
| `mc_utils.py` | DIMACS output, GANAK calls, and exact-count parsing |
| `data_utils.py` | PMLB data loading and train/test splitting |
| `train_models.py` | Decision tree training and tree statistics |
| `config.py` | Dataset, training, and path settings |
| `requirements.txt` | Python dependencies |
| `tools/ganak` | GANAK executable |

## Citation

If you use this code, please cite **Quantifying Feature Criticality in Decision Trees: Complexity and Algorithms**, accepted at AAAI 2027.

## Questions

Please use the [issue tracker](https://github.com/XuanxiangHuang/DtFcp/issues) for questions and bug reports.
