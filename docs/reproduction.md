# Independent study workflow

Use a new private run directory for each experiment. The paper checks stay in
[the author workflow](publication.md). A newly trained network can give different
predictions even with the same seed. Its assets cannot certify a paper proof.

If you only want to fit our models on OAI, use the [primary model guide](p0.md).
For the full comparison, prepare both cohorts, train the four baseline families
separately and then run the stages below. `all` consumes those baseline results.
It cannot create them from raw radiographs.

## Inputs and order of work

1. Use the Python 3.11 [publication dependencies](../requirements/publication.txt)
   at the repository root. Follow the [device notes](environments.md) for CUDA.
   Complete [HCGN setup](hcgn.md#restore-the-study-files) and the [CPU check](../README.md#cpu-check) first. Study training needs one visible CUDA
   device and a Git checkout. Keep the checkout and the input files fixed.
2. Obtain OAI V00 and MOST M00 images, grades and landmark files under the relevant
   data access agreements. BoneFinder and its models must be obtained separately.
   Use the directory conventions in the [OAI and MOST input guide](inputs.md). For OAI supply flat
   numeric DICOM names and a 148-point file per person, left then right. Grid41
   needs development and test radiographs. An OAI test collection alone cannot
   train the placement control. The attribution stage writes separate 74-point
   files under the run root. Source files stay in place.
3. Copy [the example](reproduction.example.json) outside Git. Paths resolve from
   that JSON file. If using prepared patches, replace the single `raw` object
   with two top-level paths `"oai": "licensed/oai.h5", "most": "licensed/most.h5"`.
   Retain the image, point and MOST label paths. Choose destinations for the
   baseline runs even if you still have to train them.
4. Prepare the patch files and reconstruct QC v2 from the portable index.
   For existing H5 files this step restores the split only.

```bash
job="$HOME/kneeoa-private/experiment.json"
out="$HOME/kneeoa-private/run-01"
bash command_reproduce.sh prepare --config "$job" --out "$out"
export KNEEOA_SPLIT_DIR="$out/splits"
```

5. Train and evaluate the four [baseline families](baselines.md) in their own
   environments using the same split and H5 inputs. H5 paths and all derived
   archive roots are recorded in the private `inputs.json`. For newly prepared files
   use the two H5 files below `$out/data`. Point `scheme` at the full Scheme C
   directory including seed weights and results. Keep both Tiulpin 2020 training
   trees, their joint predictions, and the validated MOST ROI cache. The four
   remaining baseline paths point to task directories containing oai/ and most/.
   Baseline training is separate and is never launched by the commands below.
6. Reactivate the publication environment at the repository root. Keep the
   same `job` and `out` values and paths from step 4. Run each stage in order. The check
   verifies both cohorts, 100 baseline prediction files, labels, five-fold
   metadata, model pairing and the test radiographs. Grid41 also checks the
   development inputs. The P0 stage trains both tasks, the ensemble adds seeds
   21 and 84, and the placement control repeats the P0 plans. The three
   [loss refits](training-revisions.md) contribute validation results only.

```bash
(
  set -e
  for step in check p0 ensemble grid loss most-ours most-t20 \
            prepare-cam hirescam anatomy quantus numbers tables matrices
  do
    bash command_reproduce.sh "$step" --config "$job" --out "$out"
  done
)
```

The subshell stops on the first failure and returns a nonzero exit status.
With all baseline runs and raw or prepared inputs already available, a single
`bash command_reproduce.sh all --config "$job" --out "$out"` runs from prepare
in a fresh directory. The device option controls MOST member inference and
Quantus. It defaults to CPU. Supply the same option throughout the job.
Training uses CUDA, clean HiResCAM uses CPU. Device-dependent numerical
differences can cause strict replay to stop. Inspect the diagnostics before
changing environment. Keep the original tolerances.

## Output contracts and recovery

- `job.json`, `inputs.json`, `images.json` and `inputs.checked.json` bind paths
  and checked input digests. Run a single stage to continue after a completed step.
  Preserve partial results. Training and explanation programs verify reusable
  units. A partial write-once export without its final manifest must be set aside
  before retrying that stage. Never combine partial runs from different jobs.
- The [MOST stage](most-oarsi.md) exports per-fold raw logits, six OARSI heads
  plus KL. Ours sums three logits per class. Tiulpin 2020 averages A and B logits.
  Missing labels are excluded per head. The refit workflow requires the member
  digests and strict KL replay.
- `cam` contains private clean maps and perturbations. The target is the clean
  predicted KL grade in each fit. Numerical maps use native coverage. Smoothing
  and post-average peak scaling in Figure 7 apply only to display.
- `numbers` contains eight [numerical stages](numerics.md). Inspect
  `tables/tables` and `matrices/figures` separately. The table and plot manifests
  identify the refit. Figure panels based on the authors' nine selected knees,
  the paper-only narrative and the journal LaTeX project stay separate. Do not
  substitute examples selected after viewing new predictions.
- The [asset builder](publication.md) supports separate verification of each
  output with `bash command_publication.sh verify --numbers "$out/numbers" --out "$out/tables"`
  and the equivalent command for matrices. The paper reference and proof options
  reject refits. Keep numerical code, editable layouts and manuscript text separate.
