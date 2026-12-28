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

## OAI split and data access

The [QC v2 index](../manifests/oai/split_index.csv) has 8,953 ordered rows.
The two fields are `original_split` and `validation_fold`. Nine rows mark
landmark exclusions. There are no identifiers, images or clinical grades
in the index. The [restore command](inputs.md) matches the rows to knees
in a compatible local HDF5 file. Treat the expanded JSON files as private.
The separate [cohort manifest](../manifests/cohorts.json) contains digests.

Obtain [OAI](https://www.oaiknowledgebase.com/about/FAQs/) and
[MOST](https://agingresearchbiobank.nia.nih.gov/studies/most/details) data
through the appropriate access process. Follow the agreement for your data
source. The code license does not establish permission to redistribute the
ordered split or other derived materials. For NDA recipients, see the
[Data Use Certification, sections 1 and 3](https://nda.nih.gov/ndapublicweb/Documents/NDA%2BData%2BAccess%2BRequest%2BDUC%2BFINAL.pdf#page=3)
on access and subject-level derived data. The author workflow also requires
the approved image selection and the original numerical references.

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
