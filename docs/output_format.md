# Prediction exchange

Store each configuration under `<runs>/<model>/` using these model names.

| Method | Model names |
| --- | --- |
| Ours | `ours/kl`, `ours/kl_oarsi` |
| Tiulpin 2018 | `tiulpin2018/kl` |
| Tiulpin 2020 | `tiulpin2020/kl`, `tiulpin2020/kl_oarsi` |
| HCGN | `hcgn/kl` |
| DenseNet-DRS | `densenet_drs/antonycnn/kl`, `densenet_drs/densenet121_drs/kl` (Table II); `densenet_drs/densenet121/kl` (single seed, optional) |

For Tiulpin 2018 each of `scheme_c/results/{ensemble,single}` is a separate runs root containing `tiulpin2018/kl`. Both share checkpoints under `scheme_c/foldN/seedS/best.pt`. Use separate evaluation output directories.

For Tiulpin 2020, `kl_oarsi` contains same-fold ensemble predictions.
Its two checkpoints live under `joint_a/train` and `joint_b/train`. Both
single-model predictions are retained for secondary analyses.

Keep model-specific checkpoints in `train/`. Each of `oai/` and `most/` contains
`test_pred_fold1.npz` through `test_pred_fold5.npz`. Use one-based file numbers in fixed validation fold order.
All folds must cover the complete held-out cohort. Save only these arrays with `numpy.savez_compressed`.

| Key | Shape and meaning |
| --- | --- |
| `ids` | Unicode vector of N unique HDF5 group names with original leading zeros and _L or _R |
| `true_<head>` | Integer vector of N ground-truth grades, including -999 for missing OAI features |
| `prob_<head>` | Finite N × C floating-point class probabilities in ascending grade order, each row summing to one within 1e-5 |
| `pred_<head>` | Integer vector of N argmax grades, first maximum wins |

Always include `kl` with C=5. For OAI joint evaluation also include
`jsnm jsnl osfm ostm ostl osfl` with C=4. MOST evaluation only requires KL.
The order of rows can vary. For each head, hash sorted pairs of knee ID and integer grade with
`kneeoa.evaluation.cohorts.fingerprint`. The reference in `manifests/cohorts.json` derives from the
corrected local OAI V00 and MOST M00 HDF5 labels. This detects cohort or label changes even for a single method.
Never commit identifiers, predictions, model weights or private data files.

For `--check`, include a sibling `metrics.json` with `dataset`, `task`, `protocol_sha256` (the frozen OAI fold
digest), a five-element `folds` list and `summary`. Each fold maps head names to `n, acc, f1, kappa`.
Each summary maps head names to metrics and then `mean, std`. Keep full precision.
The comparison uses an absolute tolerance of 1e-12. If checkpoint records are supplied, they must agree
between OAI and MOST. Matching metadata alone cannot verify which weights generated a file.
