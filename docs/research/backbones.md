# Which pretrained image models should we shortlist?

Research for [issue 6](https://github.com/PSergio984/disaster-damage-triage/issues/6). Sources read on 1 January 2027. Nothing was trained, exported or timed here. Lines marked **Inference** are our reasoning, not something a source says.

## Answer

1. **EfficientNet-B0: train first.** It is the small one, meant for the free host.
2. **BiT-50 (ResNetV2-50x1): train second.** It is the only one on the list with published results on LADI v2.
3. **ConvNeXt-Tiny: drop first if time runs short.** It has the best ImageNet score here, but no published LADI v2 result that we found.
4. **MobileNetV4-Conv-Small: reserve.** Train it only if EfficientNet-B0 turns out too slow or too big for the host.

Feed the models the whole photo at about 672 x 448, not the usual 224 x 224. See [Input resolution](#input-resolution).

## Comparison

All four come from `timm` (1.0.32 is the [current release](https://pypi.org/project/timm/)), so one training script can load them all.

| | EfficientNet-B0 | BiT-50 | ConvNeXt-Tiny | MobileNetV4-Conv-Small |
|---|---|---|---|---|
| Role | Train first, host this | Train second | Third, drop first | Reserve |
| `timm` weights | [`efficientnet_b0.ra4_e3600_r224_in1k`][b0] | [`resnetv2_50x1_bit.goog_in21k_ft_in1k`][bit] | [`convnext_tiny.in12k_ft_in1k_384`][cnx] | [`mobilenetv4_conv_small.e2400_r224_in1k`][mnv4] |
| ImageNet top-1 [[1]][r1] | 78.57% at 224, 79.36% at 256 | 80.39% at 448 | 85.15% at 384 | 73.76% at 224, 74.64% at 256 |
| Parameters [[1]][r1] | 5.29 M | 25.55 M | 28.59 M | 3.77 M |
| Weight file (from each model's file list) | 21.4 MB | 102.2 MB | 114.4 MB | 15.2 MB |
| Native input (model card) | 224 train, 256 test | 448 | 384 | 224 train, 256 test |
| Weights licence (model card) | Apache-2.0 | Apache-2.0 | Apache-2.0 | Apache-2.0 |
| Code licence [[2]][r2] | Apache-2.0 | Apache-2.0 | Apache-2.0 | Apache-2.0 |
| ONNX export | General `timm` script; this model not confirmed | Same | Same | Same |
| CPU time per photo, i7-12700H [[3]][r3] | 10.7 ms at 224, 12.1 ms at 256 | 144.7 ms at 448 | 93.1 ms at 384 | 4.0 ms at 224, 5.0 ms at 256 |
| CPU time per photo, i9-10940X [[4]][r4] | 9.9 ms at 224, 9.8 ms at 256 | 66.9 ms at 448 | 26.0 ms at 384 | 4.1 ms at 224, 4.6 ms at 256 |
| CPU time on the free host | Needs measuring | Needs measuring | Needs measuring | Needs measuring |
| Batch in `timm`'s training test on an RTX 3090 (24 GB) [[5]][r5] | 512 at 224 | 32 at 448 | 96 at 384 | Not listed |

The CPU times are for PyTorch compiled with dynamo, one photo at a time. They are not ONNX Runtime times, and a free host will be much slower than either chip. Use them only to rank the models.

`torchvision` also has three close equivalents with [published scores](https://docs.pytorch.org/vision/stable/models.html): EfficientNet-B0 (77.69%), ConvNeXt-Tiny (82.52%) and ResNet-50 (80.86%). We prefer `timm` because its weights score higher for the first two and each has a stated licence.

## What the LADI v2 paper did

Source: [arXiv 2406.02780](https://arxiv.org/abs/2406.02780), sections 3.2 and 4, tables 1 and 2.

- **Models.** The authors fine-tuned 25 pretrained classifiers from Hugging Face, kept the best two and tuned those. The paper does not list the 25, so we cannot tell whether our other picks were among them.
- **Small model:** BiT-50, pretrained on ImageNet-1k. **Large model:** Swin v2 Large, pretrained on ImageNet-21k, then fine-tuned on ImageNet-1k.
- **Training:** AdamW for 50 epochs, with the learning rate multiplied by 0.9 as it decays. Starting rate 0.0001 for BiT-50 and 0.00005 for Swin v2.
- **Metric:** mean average precision (mAP) over 12 labels. The paper does not say how it averages across labels.
- **Data:** 8,030 training, 892 validation and 1,041 test photos.

| Model | Tuned | Pretrained on LADI v1 | Validation mAP | Test mAP | Gap |
|---|---|---|---|---|---|
| BiT-50 | No | No | 89.6 | 89.0 | 0.6 |
| Swin v2 | No | No | 88.7 | 86.0 | 2.7 |
| **BiT-50 (released small)** | Yes | No | 93.3 | 91.1 | 2.2 |
| Swin v2 | Yes | No | 93.8 | 92.3 | 1.5 |
| BiT-50 | Yes | Yes | 87.9 | 85.9 | 2.0 |
| **Swin v2 (released large)** | Yes | Yes | 93.8 | 92.6 | 1.2 |

The gap column is our subtraction.

**Why test is lower.** Validation photos come from the same 2015-2022 disasters as the training photos. Test photos come from 2023 disasters, with a different mix of hazards and fewer photos showing damage. So a validation score will look better than real use, and we should report both.

**Model size bought little.** The large model has about 8 times the parameters (195.2 M against 23.5 M, from the [large][mlarge] and [small][msmall] model files) and scored 1.5 points higher on test. Its weight file is 781 MB, so we rule it out for a 512 MB host.

### What the MITLL model cards add

- They give no scores. They point to the paper.
- There are two versions of each model. The `-reference` ones were trained on the training split only. The main ones were [trained on all splits][msmall], test included, so **never score a main version on the test split**.
- The paper does not state an input size. The released settings do: [448 x 448 for small][psmall], [256 x 256 for large][plarge].
- The small model's settings shrink the short side to 448, then cut out the centre square. On a 3:2 photo that throws away a third of the width.
- All four cards give an MIT licence. The [base BiT-50 card](https://huggingface.co/google/bit-50) says Apache-2.0.

## Input resolution

The default dataset download has photos [resized to fit within 1800 x 1200](https://huggingface.co/datasets/MITLL/LADI-v2-dataset). This is how wide a 30-pixel-wide patch of damage ends up after shrinking a full 1800 x 1200 photo (our arithmetic):

| Short side fed to the model | 30 px becomes |
|---|---|
| 224 | 5.6 px |
| 256 | 6.4 px |
| 384 | 9.6 px |
| 448 | 11.2 px |

**Inference:** at 224, small damage is close to gone before the model sees it. The paper's small model, at 448, came within 1.5 points of a model 8 times its size at 256. That fits the idea that resolution matters, but the two also differ in design and pretraining, so it is not proof.

Recommended, all **inference**:

- Use **672 x 448** (width x height) for every model. It keeps the 3:2 shape, loses no part of the photo, and both sides divide by 32. Pad photos of other shapes.
- Do not centre-crop, and keep random crops mild. The labels describe the whole photo, so a crop can remove the damage but keep the label.
- Train EfficientNet-B0 a second time at **384 x 256**. That one extra run shows whether resolution matters on this data, and gives a cheaper model for the host.

The published settings mark all four as not tied to one input size (`fixed_input_size: false` in each model's `config.json`).

The cost: 672 x 448 has 6 times the pixels of 224 x 224, so expect roughly 6 times the work for EfficientNet-B0. ImageNet scores in the table do not apply at the new size.

## Will they train on 12 GB?

**Inference, not tested.** Halving `timm`'s 24 GB batch sizes, then scaling by pixel count, gives rough starting batches at 672 x 448 with mixed precision: about 40 for EfficientNet-B0, 20 for ConvNeXt-Tiny and 10 for BiT-50. Lower them if memory runs out. BiT-50 uses [group normalisation][resnetv2], which does not depend on batch size, so a small batch should be safe.

On the RTX 3090, `timm` measured [147.8 training photos per second][r5] for BiT-50 at 448 and 282.4 for ConvNeXt-Tiny at 384. For 8,030 photos that is about 54 and 28 seconds per pass, before the cost of loading photos. Our card and our larger input will be slower.

## Licences

- `timm` code is Apache-2.0, and each of the four model cards lists its weights as Apache-2.0.
- There is a catch. The [`timm` README][r2] says ImageNet was released for non-commercial research only, that the effect on pretrained weights is unclear, and that one should assume the dataset's terms apply to weights its author trained. That is fine for a course project, **as we read it**, but get advice before any commercial use.
- `torchvision` code is [BSD 3-Clause](https://github.com/pytorch/vision/blob/main/LICENSE). Its [README](https://github.com/pytorch/vision#pre-trained-model-license) says weights may carry their own terms and leaves the check to you.

## ONNX export

- PyTorch calls its [`dynamo=True` exporter](https://docs.pytorch.org/docs/2.16/onnx_export.html) the recommended way to export. It has been the default since PyTorch 2.9. The result can run on [ONNX Runtime](https://docs.pytorch.org/docs/2.16/onnx.html).
- `timm` ships an [export script][onnxs] that takes a model name and an input size. The same file warns that most new PyTorch and ONNX releases break something, so pin the versions.
- Avoid `timm` names starting with `tf_` if we want flexible input sizes. Most of them [fix their padding to one size at export][onnxu]. None of our four is a `tf_` model.
- We found no official list confirming these four models. **Export each untrained model and compare its output with PyTorch before spending time on training.**

## Order of work

1. Export EfficientNet-B0 untrained at 672 x 448 and measure speed and memory on the host. If it fails, try 384 x 256, then MobileNetV4.
2. Train EfficientNet-B0 and get the whole path working, from photo to API answer.
3. Train BiT-50. The paper's 91.1 test mAP is a rough sanity check. It is not a like-for-like target: our weights were pretrained on ImageNet-21k, theirs on ImageNet-1k, and our labels may differ.
4. Run EfficientNet-B0 at 384 x 256.
5. Train ConvNeXt-Tiny only if the deadline of 4 January 2027 allows.

**Considered and left out:** Swin v2 Large (too big) and EfficientNetV2-S ([84.33% at 384][r1], 21.46 M parameters). V2-S is a sound model, but it would fill the same slot as ConvNeXt-Tiny, and its best-scoring `timm` weights we checked are a `tf_` version.

## Still unknown

- Speed and memory on the free host, for every model. Nothing here shows that any of them fits in 512 MB once the web server and ONNX Runtime are loaded. EfficientNet-B0 is the best bet because its weights are only 21.4 MB.
- Whether each model exports cleanly with the versions we pin.
- Real batch sizes and training time on the 12 GB card.
- How EfficientNet-B0, ConvNeXt-Tiny and MobileNetV4 score on LADI v2. We found no figure in the paper or the model cards.
- How much the higher resolution helps. The extra EfficientNet-B0 run is there to answer that.

[b0]: https://huggingface.co/timm/efficientnet_b0.ra4_e3600_r224_in1k
[bit]: https://huggingface.co/timm/resnetv2_50x1_bit.goog_in21k_ft_in1k
[cnx]: https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k_384
[mnv4]: https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k
[r1]: https://github.com/huggingface/pytorch-image-models/blob/9b7c6b6ce9308896983d5b5191b98f6001d31dac/results/results-imagenet.csv
[r2]: https://github.com/huggingface/pytorch-image-models/blob/9b7c6b6ce9308896983d5b5191b98f6001d31dac/README.md#licenses
[r3]: https://github.com/huggingface/pytorch-image-models/blob/9b7c6b6ce9308896983d5b5191b98f6001d31dac/results/benchmark-infer-fp32-nchw-pt240-cpu-i7_12700h-dynamo.csv
[r4]: https://github.com/huggingface/pytorch-image-models/blob/9b7c6b6ce9308896983d5b5191b98f6001d31dac/results/benchmark-infer-fp32-nchw-pt240-cpu-i9_10940x-dynamo.csv
[r5]: https://github.com/huggingface/pytorch-image-models/blob/9b7c6b6ce9308896983d5b5191b98f6001d31dac/results/benchmark-train-amp-nhwc-pt112-cu113-rtx3090.csv
[onnxs]: https://github.com/huggingface/pytorch-image-models/blob/9b7c6b6ce9308896983d5b5191b98f6001d31dac/onnx_export.py
[onnxu]: https://github.com/huggingface/pytorch-image-models/blob/9b7c6b6ce9308896983d5b5191b98f6001d31dac/timm/utils/onnx.py
[resnetv2]: https://github.com/huggingface/pytorch-image-models/blob/9b7c6b6ce9308896983d5b5191b98f6001d31dac/timm/models/resnetv2.py
[msmall]: https://huggingface.co/MITLL/LADI-v2-classifier-small
[mlarge]: https://huggingface.co/MITLL/LADI-v2-classifier-large
[psmall]: https://huggingface.co/MITLL/LADI-v2-classifier-small-reference/blob/main/preprocessor_config.json
[plarge]: https://huggingface.co/MITLL/LADI-v2-classifier-large-reference/blob/main/preprocessor_config.json
