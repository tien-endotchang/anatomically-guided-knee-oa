# External Joint OARSI evaluation

Use a separate private output tree. Set PYTHONPATH=src and KNEEOA_SPLIT_DIR to the
QC v2 manifest directory. Use the Ours, evaluation and Tiulpin 2020 requirements in
compatible environments (both paths read the MOST patch HDF5, OpenCV and pydicom).
The reporting entry point uses the same dependencies. The original MOST CLI and archived results retain the KL-only schema.
For the verified two-cohort review, see [manuscript generation](manuscript.md).

Define H5 as the M00 patch file, CSV as the baseline label CSV, P0 as the locked
Ours kl_oarsi directory containing train/ and most/, TI as the directory containing
joint_a/, joint_b/ and kl_oarsi/, CACHE as inputs/most containing roi/ and manifest
files, III as the original Table_III.csv, and OUT as a new private directory.

    python -m kneeoa.evaluation.most_oarsi ours --root "$P0" --h5 "$H5" --labels "$CSV" --out "$OUT/ours"
    python -m kneeoa.evaluation.most_oarsi tiulpin2020 --root "$TI" --cache "$CACHE" --h5 "$H5" --labels "$CSV" --out "$OUT/tiulpin2020"
    python -m kneeoa.reporting.most_table --oai "$III" --ours "$OUT/ours" --tiulpin2020 "$OUT/tiulpin2020" --h5 "$H5" --labels "$CSV" --out "$OUT/table"
    (cd "$OUT/table" && tectonic --only-cached Review.tex)

Omit the --tiulpin2020 argument for a draft with explicit dashes. Use a fresh
output path for each command. The default device is CPU. Pass --device cuda on a
compatible host. Only use verified local caches. No preparation or training is invoked.

Baseline V0 columns are joined by MOSTID and anatomical side. JSL/JSM correspond
to JSNL/JSNM. Follow the frozen preprocessing half-up rounding convention for
fractional grades. Verify raw label fingerprints before converting auxiliary
codes 8 and 9 to -999. Mask -999 per head. Retain zeroes. The empty MOST
aux_feature is unused. The two pipelines have distinct image orientation conventions.

Every fold checks a deterministic subset spanning sides and observed grades at
batch sizes 1 and 16 before full inference. Require identical classes and absolute
probability differences no greater than 1e-5 across batches and for replayed KL
versus the archived fold. Ours uses locked per-knee BN. Tiulpin averages A/B
logits before softmax. No fold pooling. The report verifies file hashes, ordered
IDs, grades, probabilities and class predictions, recomputes metrics independently
from confusion counts, and reports population SD across folds. Fold CSV scores
are fractions, summary columns are percentages. QWK differences are descriptive.

    python -m unittest discover -s tests -p test_most_oarsi.py

## Local Tiulpin 2020 evaluation on Apple MPS

Use this option only for a separately reviewed local run. The default command
retains the strict KL check above. Local mode keeps all input and batch checks,
records the archived CUDA KL discrepancies and saves the two members' logits.
It checks CPU singleton predictions for the pilot, every KL disagreement and
every eligible top-two probability gap at most 0.002 across all seven heads.
The gap selects cases for inspection. It does not bound CUDA differences.
CPU class changes or absolute differences above 1e-5 stop the run.

    python -m kneeoa.evaluation.most_oarsi tiulpin2020 --device mps --local-mps \
      --root "$TI" --cache "$CACHE" --h5 "$H5" --labels "$CSV" --out "$OUT/mps"

Inspect run.json, including each fold's changed count, maximum error and strict
pass flag. For the selected run, set MPS_SHA to its reviewed run.json SHA-256.
Use the original digest when rebuilding rather than computing a replacement
from an unverified directory. The report rechecks the KL files and checkpoint
identities, reconstructs the ensemble from logits, and audits the CPU subsets.

    python -m kneeoa.reporting.most_table --oai "$III" --ours "$OUT/ours" \
      --tiulpin2020 "$OUT/mps" --mps-reference "$TI/kl_oarsi/most" \
      --mps-run-sha256 "$MPS_SHA" --h5 "$H5" --labels "$CSV" --out "$OUT/table"
    (cd "$OUT/table" && tectonic --only-cached Review.tex)

For an existing archive with separate private_cpu_<fold>.npz files, add
--cpu-checks DIR. Files must cover exactly the selected knees in the original
order. The output includes KL_replay.csv (MPS minus CUDA in percentage points)
and CPU_boundary.csv (aggregate counts and maximum absolute errors). Keep
Table II and the original KL archive intact. Local OARSI scores describe a new
evaluation of the frozen models. The CPU subset cannot establish CUDA OARSI
agreement. All predictions, reports and logs stay outside version control.

## Member exports for the revised tables

For new training use [the independent workflow](../../../docs/reproduction.md). For the locked
study, provide `--extra-seeds` with the root containing both additional Joint runs
and their results. Set both `most_oarsi.ours` and `most_seeds` to that new output.
The five sets of `s21`, `s42` and `s84` files accompany the usual prediction
archives. Tiulpin 2020 exports both `joint_a` and `joint_b` in normal mode too.

For the authors' original CPU member replay, the separate `--paper-members`
argument requires the retained 15-file inventory and exact equality of IDs and
all seven logit arrays for every member. It records the additional seed KL
probability differences against the separate legacy ensemble export, including
any tolerance failures, and rejects any class change. A successful CPU member
comparison does not imply strict probability agreement with the legacy export.
This option cannot be used with a refit. The legacy local MPS check for
Tiulpin 2020 is a separate descriptive analysis.
