# Grid41 placement control

This workflow reproduces the placement experiment from `7bf239d` for Table VI
and Table S7. Start with the [P0 inputs and environment](p0.md). Supply the
full OAI baseline DICOM and BoneFinder trees for all eligible development and
test knees. The held-out radiographs alone cannot train the two models.

```bash
grid=/path/to/private/new-grid
images=/path/to/oai/images
points=/path/to/oai/points
bash scripts/methods/ours_grid41.sh check --images "$images" --points "$points" --out "$grid"
bash scripts/methods/ours_grid41.sh all --images "$images" --points "$points" --out "$grid"
```

The CPU check constructs a private H5, reproduces every original anatomical
crop as a side, scale and image check, and replaces only the patch centers.
A 5 by 9 grid without the four corners follows the tibial plateau. Each knee
retains 41 patches of 16 by 16 pixels. Both placements use the same QC v2
folds and P0 training settings. Estimate normalization independently within
each training fold. The cache is bound to the input H5, split, code revision
and source paths. Use a fresh directory after any change to the source images
or points, including changes at the same path.

The all action reuses a verified cache, trains KL and Joint with seed 42 on
one visible CUDA device, then evaluates both on OAI. The output includes
`oai_summary.csv` and per-fold archives in the same task layout as P0.
Keep these exports separate from anatomical runs. The [numerical workflow](numerics.md)
for the paper checks the archived training and prediction inventories.
