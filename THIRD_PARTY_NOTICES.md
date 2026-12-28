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

## HCGN and other study sources

- [HCGN](https://github.com/ddw2AIGROUP2CQUPT/HCGN/tree/32bc88665a409ca3c0b428a351c8081856b9b184)
  by Yang, Tang, Zou and Dai. The headers of `HCGN.py` and `convnext_fcn.py`
  credit Yang Xionghui. We found no repository-wide license at this revision.
  The backbone and ViG notices above cover their respective upstream projects
  only. Keep the three files described in the [HCGN guide](docs/hcgn.md)
  out of public source bundles. Obtain the pinned inputs from the authors
  separately for authorized use.
- [Joint-KneeOA-Grading](https://github.com/christinehs0623/KneeOA_reproduction/tree/73b06a12130c54cbac451b051bdbf3da0a80b10f/Joint-KneeOA-Grading)
  informed the [joint model, data loading and preparation](src/kneeoa/methods/ours/).
  We found no separate license in this directory. Confirm permission and
  contributor credit for incorporated material before distribution.
- [DeepKnee](https://github.com/imedslab/DeepKnee/tree/53b6d5745a2d6cb3344bd6465cf42317592d2c6e)
  states research-only terms. [KneeOARSIGrading](https://github.com/imedslab/KneeOARSIGrading/tree/fb5ddb7a2ff36dfb7b429a7b2739854d94568003)
  excludes commercial use of its code and pretrained models. See the
  [2018](docs/tiulpin2018.md) and [2020](docs/tiulpin2020.md) reproduction
  notes. Review any adapted code, including shared preprocessing, separately.

Dependencies, pretrained weights, BoneFinder, OAI and MOST data and manuscript
assets have separate terms. See the [release checklist](docs/release-review.md).
