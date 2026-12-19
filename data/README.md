# Data

No dataset is redistributed in this repository.

## UCI datasets (via OpenML)

`scripts/matched_rewiring.py` and `scripts/certificate_rates.py` fetch these with `sklearn.datasets.fetch_openml` and cache them under `./data_cache/`:

| Name | OpenML | Notes |
|---|---|---|
| Seeds | name=`seeds`, version 1 | |
| Glass | data_id 41 | |
| Ionosphere | data_id 59 | |
| Vehicle | data_id 54 | |
| Segmentation | data_id 36 | |
| Yeast | data_id 181 | |
| Sonar | data_id 40 | |
| Ecoli | data_id 39 | two classes contain only two points |
| Optdigits | data_id 28 | |
| Pendigits | data_id 32 | |
| Letter-5k | data_id 6 | stratified subsample of 5,000 points, `random_state=0` |

Preprocessing (identical in all scripts): numeric columns only, `StandardScaler`; PCA to 64 components if the dimension exceeds 128 (not triggered by these datasets); the positive graph is the symmetrized unweighted 10-nearest-neighbour graph in the standardized space; class labels are used only to construct the controlled constraint sets and to score ARI.

## Large-scale and label-noise data

- MNIST, Fashion-MNIST, CIFAR-10, Covertype, KDD99: standard distribution sites; the anchor-graph scripts state the expected file names at the top.
- CIFAR-10N and CIFAR-100N human annotations: http://noisylabels.com (Wei et al., ICLR 2022); place `CIFAR-10_human.pt` / `CIFAR-100_human.pt` where `real_cons_v1.py` / `real_cons_c100n_v1.py` expect them.
- Cora and CiteSeer: standard public versions.
