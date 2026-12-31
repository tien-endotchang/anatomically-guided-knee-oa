# Third-party notices

The [MIT license](LICENSE) covers this project's own contributions.
Third-party components retain their own terms. When redistributing code,
keep the applicable copyright and license notices, including those for
adapted components.

## Sources and license notices

| Source | Use in this study | Original notice |
| --- | --- | --- |
| [grading-knee-oa-using-densenets](https://github.com/almikh/grading-knee-oa-using-densenets/tree/1e410c9b00d2929720dc9b2665858f1dadabea2f) | We used Mikhaylichenko and Demyanenko's [model builders](src/kneeoa/methods/densenet_drs/custom_models.py) for [AntonyCNN, DenseNet121 and DenseNet121-DRS](docs/densenet_drs.md). We updated the DenseNet calls to use torchvision's `weights` argument. | [MIT, Pingjun Chen](LICENSES/DenseNet.txt) |
| `focused-patch-KOA` (`73b06a1`) | Earlier implementation of [anatomically-focused patches for knee OA grading](#earlier-patch-based-implementations). | [MIT, Tien-En Chang](LICENSES/focused-patch-KOA.txt) |
| [ConvNeXt](https://github.com/facebookresearch/ConvNeXt/tree/048efcea897d999aed302f2639b6270aedf8d4c8) | The [HCGN baseline](#hcgn) uses a ConvNeXt-Tiny backbone. | [MIT, Meta Platforms, Inc. and affiliates](LICENSES/ConvNeXt.txt) |
| [Vision GNN (ViG)](https://github.com/huawei-noah/Efficient-AI-Backbones/tree/f90e129b645c3b1684fe07cd361cd557d0ad71f7/vig_pytorch) | HCGN uses ViG's graph construction code in `torch_edge.py`. The restored file retains the Huawei header. | [Apache 2.0, Huawei Technologies Co., Ltd.](LICENSES/ViG.txt) |

## HCGN

We used Yang et al.'s [HCGN implementation at revision `32bc886`](https://github.com/ddw2AIGROUP2CQUPT/HCGN/tree/32bc88665a409ca3c0b428a351c8081856b9b184).
We found no repository-wide license at that revision, so we excluded three
source files from this distribution. The ConvNeXt and ViG licenses cover
only their respective upstream components.

The [HCGN guide](docs/hcgn.md#restore-the-study-files) explains how to
obtain the three files separately for authorized use and restore the
implementation used in the study.

## Earlier patch-based implementations

Our models build on `focused-patch-KOA`. We adapted the
[MIL model](src/kneeoa/methods/ours/model.py),
[data loading](src/kneeoa/methods/ours/dataset.py),
[patch extraction](src/kneeoa/methods/ours/preprocessing/patch_extraction.py)
and [training code](src/kneeoa/methods/ours/train_k_fold.py) from
`Joint-KneeOA-Grading` (revision `73b06a1`).

The two implementations share code. We found no separate license in
`Joint-KneeOA-Grading`. The [MIT license for focused-patch-KOA](LICENSES/focused-patch-KOA.txt)
does not establish the terms for code unique to `Joint-KneeOA-Grading`.

## Tiulpin reproductions

### DeepKnee (2018)

The [DeepKnee terms at revision `53b6d57`](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/README.md#license)
restrict the upstream code to research use.

Our [Tiulpin 2018 reproduction](docs/tiulpin2018.md) follows the
shared-weight architecture and image processing described by Tiulpin et al.
We also adapted their preprocessing and intensity augmentation for our
patch-based models. The [augmentation code](src/kneeoa/methods/ours/data_augmentation.py)
credits Aleksei Tiulpin, University of Oulu (2017).

### KneeOARSIGrading (2020)

The [KneeOARSIGrading terms at revision `fb5ddb7`](https://github.com/imedslab/KneeOARSIGrading/blob/fb5ddb7a2ff36dfb7b429a7b2739854d94568003/README.md#license)
prohibit commercial use of the upstream code and pretrained models.

For our [Tiulpin 2020 reproduction](docs/tiulpin2020.md), we trained the
KL-only and joint models on our OAI folds using separately obtained
[ImageNet weights](docs/tiulpin2020.md#prepare-the-imagenet-weights) for
SE-ResNet-50 and SE-ResNeXt-50. We did not use or redistribute the
authors' pretrained OA grading models.

In our [joint MIL model](src/kneeoa/methods/ours/model.py), we adapted
Tiulpin and Saarakkala's [multi-head design](https://github.com/imedslab/KneeOARSIGrading/blob/fb5ddb7a2ff36dfb7b429a7b2739854d94568003/oarsigrading/training/model.py#L79-L110)
to use one linear layer per grading task.

## Data and other materials

The software license does not cover study data, the OAI split index,
third-party weights, BoneFinder, manuscript materials or fonts.

Follow the applicable data-use agreements before redistributing study
data or derived materials. For data obtained through NDA, see sections
1 and 3 of the [Data Use Certification](https://nda.nih.gov/ndapublicweb/Documents/NDA%2BData%2BAccess%2BRequest%2BDUC%2BFINAL.pdf#page=3).

See [Data and access](README.md#data-and-access) for cohort access
instructions.
