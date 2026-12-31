# Historical workflows from v1.0.0

Use the [current training guide](../../docs/p0.md) for per-knee batch normalization,
the [baseline guide](../../docs/baselines.md) for the four baseline studies,
the [publication workflow](../../docs/publication.md) for Tables I–VI and S1–S7,
and the [numerical guide](../../docs/numerics.md) for the 10,000-draw comparisons.

These files document earlier experiments. Their paths, figure numbers, commands
and table labels refer to the original checkout. To replay an old command, use
a separate checkout of tag `v1.0.0` with its original directory structure.
The archived test files have an extra `.txt` suffix to keep them out of
test discovery. The [current launcher tests](../../tests/test_baseline_launchers.py)
exercise all four entry points.

| File | Historical purpose |
| --- | --- |
| [Running-BN launcher](command_ours.txt) | Earlier normalization experiment. The script expects the repository root. |
| [HCGN commands](command_hcgn.txt) | Server-specific HCGN jobs |
| [AntonyCNN and DenseNet commands](command_densenet_drs.txt) | Server-specific single and ensemble jobs |
| [Tiulpin 2018 commands](command_tiulpin2018.txt) and [job wrapper](scripts/methods/tiulpin2018/command.txt) | Earlier GPU allocation and launch procedure |
| [Tiulpin 2020 commands](command_tiulpin2020.txt) and [setup helper](scripts/methods/tiulpin2020/mario.py) | Earlier server environment and weight setup |
| [Tiulpin 2018 tests](tests/test_tiulpin2018_launcher.py.txt) and [Tiulpin 2020 tests](tests/test_tiulpin2020_launcher.py.txt) | Tests of the archived launchers |
| [Manuscript report](docs/manuscript.md) | Combined review with Tables S1–S13 |
| [Grid41 report](docs/grid41-report.md) | Standalone Tables S10–S13 |
| [HiResCAM report](docs/hirescam.md) | Earlier display variants, analyses and 2,000-draw intervals |
| [MOST OARSI report](docs/most-oarsi.md) | Two-model report and local MPS diagnostics |
| [Wide Table III](Table_III_wide.tex) | Alternative historical layout |
