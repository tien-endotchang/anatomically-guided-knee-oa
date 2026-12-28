# Data, code and release review

## What can be reproduced from a checkout

The [CPU check](../scripts/check_cpu.sh) builds small synthetic cohorts.
It does not download patient data, study weights or the private manuscript.
The [independent workflow](reproduction.md) assumes authorized local inputs.
The [author proof](publication.md) additionally uses the retained runs, figure
selection, reference CSVs and LaTeX project.

Keep jobs in private directories. Some original launchers use the ignored `runs/` directory. A job contains local paths, fold identities,
images, predictions, weights and member logits. Figure components, masks and
landmarks may expose individual participants. Review the permission to share
any derived material separately. Do not distribute the BoneFinder application,
landmark models, third-party checkpoints, fonts or journal template with this code.

The portable QC v2 index contains the original split and validation fold per
eligible row, including exclusions. It requires the local H5 order to restore
knee IDs. The cohort manifest holds aggregate digests. Use these files under the applicable data
access agreements. The author workflow also requires the approved image
selection and the original numerical references.

## Source and output handling

The source includes training, evaluation and reporting code, example
configurations, synthetic tests and the two split metadata files.
[Training identifiers](training-revisions.md) record the provenance of the
study. This standalone repository has its own Git history.

Review the [third-party notices](../THIRD_PARTY_NOTICES.md) before using
external sources. The three [HCGN files](hcgn.md#restore-the-study-files)
are restored in your checkout for authorized use. They are excluded from the
source distribution. Keep them out of redistributed copies. Retain `LICENSES/`
and the original notices with applicable code.

Keep the local workflow configuration and all study inputs outside the
repository. Image panels, derived files and statistical outputs can require
separate permission for redistribution.
