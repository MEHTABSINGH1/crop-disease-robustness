# From Lab to Field: Robustness of CNNs vs. Vision Transformers for Crop-Disease Detection

**Mehtab Singh** · M.Tech Data Science & AI, IIIT Dharwad · report: [`report/crop_shift_report.pdf`](report/crop_shift_report.pdf)

Crop-disease classifiers reach ~99% on PlantVillage, but PlantVillage photos are single leaves on a plain lab background. Farmers' photos are not. This study trains CNNs and Vision Transformers **only on lab images** and tests them on **real field images of the same 27 classes** (PlantDoc), then asks what recovers the lost accuracy: stronger augmentation, a leaf **background-swap** augmentation, self-supervised pre-training, or label-free **test-time adaptation**. It also measures calibration and where the models look (Grad-CAM).

![lab vs field](results/figures/lab_vs_field.png)

## TL;DR

| Backbone (seed 0) | Training | Lab acc | **Field acc** | Drop | Field ECE |
|---|---|---|---|---|---|
| ResNet-50 (CNN) | standard | 96.2 | 22.9 | 73.3 | 35.9 |
| ResNet-50 (CNN) | **background swap** | 92.8 | 30.4 | 62.4 | 20.8 |
| DeiT-S (Transformer, supervised) | standard | 98.0 | 26.4 | 71.6 | 11.3 |
| DeiT-S (Transformer, supervised) | **background swap** | 94.9 | **35.1** | 59.8 | 9.4 |
| ViT-S DINO (Transformer, self-supervised) | standard | 97.4 | 18.2 | 79.2 | 18.1 |
| ViT-S DINO (Transformer, self-supervised) | **background swap** | 93.7 | 26.5 | 67.2 | 11.2 |

*Lab = PlantVillage test images of leaves never seen in training (1,946); field = 2,087 PlantDoc photos of the same 27 classes, never used for training or model selection. Chance is 3.7%. Full tables: [`results/RESULTS.md`](results/RESULTS.md).*

**Findings**
1. **The lab-to-field gap is huge: 72–79 points.** Every model scores 96–98% on new lab leaves and 18–26% on field photos of the same diseases.
2. **Taking the background away as a cue helps every model.** Pasting segmented leaves onto random textures raised field accuracy by **+7.5, +8.7 and +8.3 points** (ResNet-50, DeiT-S, DINO; paired bootstrap over images, 95% CIs all above +5, p < 0.001). It costs 3–4 points in the lab, a trade worth making.
3. **The Transformer beats the CNN of the same size:** DeiT-S is +3.5 points over ResNet-50 with standard training and +4.7 with background swap (CIs [+1.7, +5.3] and [+2.8, +6.7]).
4. **Self-supervised pre-training did *not* help here.** ViT-S DINO, with the same architecture as DeiT-S, was **8.2–8.5 points worse** in the field, although it is as good in the lab.
5. **Calibration breaks in the field, and lab calibration makes it worse.** ResNet-50 is 59% confident on average but 23% accurate (ECE 35.9). Temperature scaling fitted on lab data *sharpens* the models (lab T = 0.47–0.63, likely because label smoothing leaves them under-confident in the lab) and raises field ECE to **32–56%** for every model. Only a temperature fitted on field images (field-dev) brings ECE down to 2–5%.
6. **Test-time adaptation gives little.** Re-estimating BatchNorm statistics on the field stream adds **+2.2 / +2.0 points** to ResNet-50, and TENT adds nothing beyond that (+2.2 / +2.3). On the Transformers TENT changed field accuracy by at most 0.1 points, except DeiT-S with background swap, where it **lost 2.7 points**: the learning rate picked on the 462-image field-dev set (+0.2 there) did not transfer.
7. **"Looking at the leaf" is not enough.** On 400 lab images with true leaf masks (the leaf covers 59% of pixels), the share of Grad-CAM mass on the leaf is 79% for ResNet-50 and 87% with background swap, but 95–97% for DINO, the model that transfers worst, and 62–68% for DeiT-S, which transfers best. On field photos, the standard ResNet-50 classifies stock photos of apples by the **fruit**, while the background-swap model attends to the **leaf** and gets them right (figure below).

![grad-cam](results/figures/gradcam_field.png)

| | |
|---|---|
| ![reliability](results/figures/reliability_field.png) | ![per class](results/figures/per_class_field.png) |

**Limitations.** One training seed per configuration, 100 lab images per class and 3 epochs, sized for one power-limited laptop GPU (GTX 1660 Ti). The bootstrap CIs capture test-image noise, not seed-to-seed variance, so differences of a few points (finding 3) need more seeds to confirm. PlantDoc is noisy (web images, some fruit-only or multi-leaf photos), so absolute field accuracy is low for every method. The code supports more seeds, more backbones and the "strong" augmentation without background swap (`configs/`).

## 1. Data and leakage checks

| Split | Source | Images | Use |
|---|---|---|---|
| lab train | PlantVillage official train split, 27 shared classes | 26,407 (100 / class sampled per run) | training |
| lab val | 10% of PlantVillage **leaves**, held out from train | 3,215 (~2,000 subset evaluated) | checkpoint selection |
| lab test | PlantVillage official test split, **only leaves never seen in training** | 6,410 (fixed 1,946-image stratified subset evaluated) | in-domain accuracy |
| field dev | 20% of PlantDoc-train, stratified | 462 | choosing test-time-adaptation settings only |
| field test | rest of PlantDoc (official test + 80% of train) | 2,087 | **main metric** |

- **One-to-one label space.** Every PlantDoc class has exactly one PlantVillage counterpart ([`classes.py`](src/cropshift/classes.py)), so only the image distribution changes.
- **Leaf-level splits.** PlantVillage has many photos of the same physical leaf. Using its leaf map, validation leaves are disjoint from training leaves. The official test split shares 105 leaves (834 images) with training. These were **removed**, so lab accuracy measures new leaves.
- **No lab images in the field set.** PlantDoc was collected from the web. Every field image was compared against all PlantVillage images by a normalised 16×16 thumbnail hash: 0 matches. 22 near-duplicates inside PlantDoc were removed.
- **No field image is used for training or checkpoint selection.** Field-dev is used only to pick the TENT learning rate.

Counts and checks are written by [`scripts/prepare_data.py`](scripts/prepare_data.py) to `data/index/report.json`.

## 2. Models and training

| Backbone | Type | Pre-training | Params |
|---|---|---|---|
| ResNet-50 | CNN | ImageNet-1k, supervised | 23.6M |
| DeiT-S | Transformer | ImageNet-1k, supervised | 21.7M |
| ViT-S/16 DINO | Transformer | ImageNet-1k, **self-supervised (no labels)** | 21.7M |

DeiT-S and ViT-S DINO share the same architecture, so their difference isolates the pre-training objective.

ResNet-50 (CNN) and DeiT-S (Transformer) have similar size and the same supervised pre-training data, so their difference isolates the architecture.

**Training augmentations**
- **standard:** random-resized crop + horizontal flip.
- **background swap:** wider crops, flips, RandAugment, colour jitter, blur and random erasing, plus with p = 0.8 the leaf is cut out with PlantVillage's segmentation mask and pasted at a random scale and position onto a random texture (DTD, 3,760 images), so the plain lab background stops being a usable cue.

AdamW, cosine schedule with warm-up, label smoothing 0.1, 3 epochs, batch 48, 224 px, fp32. Learning rate 1e-3 for CNNs and 2e-4 for Transformers. The best epoch is chosen on lab validation. Each run trains on 100 lab images per class (2,700 images), and lab val/test are evaluated on fixed ~2,000-image subsets. This sizing lets the study run on a single laptop GPU (GTX 1660 Ti, fp32, because fp16 kernels returned NaN for ResNet-50 on this card). Seed 0 only; the code also supports more seeds, the "strong" augmentation without background swap, EfficientNet-B0 and ConvNeXt-T (`configs/`).

**Test-time adaptation** (unlabelled field stream, fixed mixed order, batch 64)
- **BN re-estimation:** normalise with each test batch's own statistics (BatchNorm models only).
- **TENT:** one online pass that minimises prediction entropy by updating only the normalisation layers' affine parameters. The learning rate is chosen from {1e-5, 1e-4, 1e-3} on field-dev.

**Metrics.** Accuracy, macro-F1, expected calibration error (ECE, 15 bins) before and after temperature scaling. Paired bootstrap over field images (5,000 resamples) for every comparison. Grad-CAM **leaf-attention ratio**: the share of CAM mass on the leaf, measured with the segmentation masks.

## 3. Reproduce

```bash
pip install -r requirements.txt          # torch: use the CUDA build for your GPU
pytest -q                                # 7 unit tests (metrics, TENT, BN adaptation, background swap)
python scripts/download.py               # PlantVillage (HF mohanty/PlantVillage), PlantDoc (GitHub), DTD (HF)
python scripts/prepare_data.py           # splits, leakage checks, image caches
python scripts/sweep.py configs/main.yaml
python scripts/tta_eval.py
python scripts/aggregate.py              # results/RESULTS.md, summary.json, figures/
python scripts/gradcam.py
```

```
src/cropshift/  classes.py (27-class mapping) · data.py (splits, augmentations, background swap)
                models.py (timm backbones) · train.py · tta.py (BN re-estimation, TENT) · metrics.py (ECE, bootstrap)
scripts/        download · prepare_data · sweep · tta_eval · aggregate · gradcam
results/        runs/*.json (config, history, metrics) · logits/*.npz (all predictions) · tta/ · figures/
```

## References

1. S. P. Mohanty, D. P. Hughes, M. Salathé. Using Deep Learning for Image-Based Plant Disease Detection. *Frontiers in Plant Science*, 2016.
2. D. Singh et al. PlantDoc: A Dataset for Visual Plant Disease Detection. *CoDS-COMAD*, 2020.
3. D. Wang, E. Shelhamer, S. Liu, B. Olshausen, T. Darrell. Tent: Fully Test-Time Adaptation by Entropy Minimization. *ICLR*, 2021.
4. S. Schneider et al. Improving Robustness against Common Corruptions by Covariate Shift Adaptation. *NeurIPS*, 2020.
5. M. Caron et al. Emerging Properties in Self-Supervised Vision Transformers (DINO). *ICCV*, 2021.
6. H. Touvron et al. Training Data-Efficient Image Transformers (DeiT). *ICML*, 2021.
7. C. Guo, G. Pleiss, Y. Sun, K. Weinberger. On Calibration of Modern Neural Networks. *ICML*, 2017.
8. R. R. Selvaraju et al. Grad-CAM. *ICCV*, 2017.
9. M. Cimpoi et al. Describing Textures in the Wild (DTD). *CVPR*, 2014.
