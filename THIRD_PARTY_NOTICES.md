# Code origins and third-party notices

The [MIT license](LICENSE) covers this project's own contributions. Each
upstream component retains its own terms. Keep the applicable notices with
any copies. This inventory does not grant additional rights.

## Included notices

| Source and version | Use in this project | Original notice |
| --- | --- | --- |
| [grading-knee-oa-using-densenets](https://github.com/almikh/grading-knee-oa-using-densenets/tree/1e410c9b00d2929720dc9b2665858f1dadabea2f) | [AntonyCNN and DenseNet builders](src/kneeoa/methods/densenet_drs/custom_models.py), updated for the torchvision weights API | [MIT, Pingjun Chen](LICENSES/DenseNet.txt) |
| [focused-patch-KOA](https://github.com/christinehs0623/KneeOA_reproduction/tree/73b06a12130c54cbac451b051bdbf3da0a80b10f/focused-patch-KOA) | Earlier patch-based work, distinct from the joint implementation below | [MIT, Tien-En Chang](LICENSES/focused-patch-KOA.txt) |
| [ConvNeXt](https://github.com/facebookresearch/ConvNeXt/tree/048efcea897d999aed302f2639b6270aedf8d4c8) | Original backbone project referenced for HCGN's ConvNeXt variant | [MIT, Meta Platforms, Inc. and affiliates](LICENSES/ConvNeXt.txt) |
| [Vision GNN (ViG)](https://github.com/huawei-noah/Efficient-AI-Backbones/tree/f90e129b645c3b1684fe07cd361cd557d0ad71f7/vig_pytorch) | HCGN's `gcn_lib/torch_edge.py` matches the ViG file byte for byte. The study adds a provenance docstring and preserves the Huawei header. | [Apache 2.0, Huawei Technologies Co., Ltd.](LICENSES/ViG.txt) |

## Separately obtained HCGN files

[HCGN](https://github.com/ddw2AIGROUP2CQUPT/HCGN/tree/32bc88665a409ca3c0b428a351c8081856b9b184)
by Yang, Tang, Zou and Dai. The headers of `HCGN.py` and `convnext_fcn.py`
credit Yang Xionghui. We found no repository-wide license at this revision.
The backbone and ViG notices above cover their respective upstream projects
only. Keep the three files described in the [HCGN guide](docs/hcgn.md)
out of public source bundles. Obtain the pinned inputs from the authors
separately for authorized use.

## Joint grading and patch preparation

[Joint-KneeOA-Grading](https://github.com/christinehs0623/KneeOA_reproduction/tree/73b06a12130c54cbac451b051bdbf3da0a80b10f/Joint-KneeOA-Grading)
informed the [joint model, data loading and preparation](src/kneeoa/methods/ours/).
We found no separate license in this directory. Confirm permission and
contributor credit for incorporated material before distribution.

## Tiulpin reproductions

The links below identify the upstream revisions used for comparison. The
project MIT license grants no additional rights to upstream code, adapted
material or pretrained weights. Retain original credits and check the terms
for any code or weights you plan to reuse or redistribute.

### DeepKnee (2018)

The [DeepKnee terms at 53b6d57](https://github.com/imedslab/DeepKnee/blob/53b6d5745a2d6cb3344bd6465cf42317592d2c6e/README.md#license)
limit the upstream code to research use. Our [reproduction](docs/tiulpin2018.md)
implements the paired-patch network, preprocessing, prediction order and
Grad-CAM comparison under the study protocol. See also the
[patch augmentation](src/kneeoa/methods/ours/data_augmentation.py) in our
models. It credits Aleksei Tiulpin, University of Oulu (2017), for the
per-patch brightness, contrast and gamma procedure. The vectorized transform
is checked against a PIL reference in [the tests](tests/test_ours.py).

### KneeOARSIGrading (2020)

The [KneeOARSIGrading terms at fb5ddb7](https://github.com/imedslab/KneeOARSIGrading/blob/fb5ddb7a2ff36dfb7b429a7b2739854d94568003/README.md#license)
exclude commercial use of the upstream code and pretrained models. Our
[reproduction](docs/tiulpin2020.md) trains SE encoders using separately obtained
ImageNet weights. In the [joint patch model](src/kneeoa/methods/ours/model.py),
`MultiTaskHead` adapts the [upstream multi-head design](https://github.com/imedslab/KneeOARSIGrading/blob/fb5ddb7a2ff36dfb7b429a7b2739854d94568003/oarsigrading/training/model.py#L79-L110)
to one linear layer per task, preserving the study checkpoint names and order.

## Data and other materials

The software license does not cover study data, the OAI split index,
third-party weights, BoneFinder, manuscript materials or fonts.
See [data and release guidance](docs/release-review.md).
