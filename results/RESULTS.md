# Results: lab-to-field robustness (PlantVillage → PlantDoc)

_6 training runs. Lab = PlantVillage test (leaf-disjoint, 1,946 images); field = PlantDoc field test (2,087 images, never used for training or model selection). Accuracy in %, one training seed (seed 0). ECE = expected calibration error (%, 15 bins)._

## 1. Lab vs. field accuracy

| Backbone | Params | Training aug. | Lab acc | Field acc | Drop | Field macro-F1 | Field ECE |
|---|---|---|---|---|---|---|---|
| ResNet-50 | 23.6M | standard aug. | 96.20 | 22.9 | 73.3 | 19.6 | 35.9 |
| ResNet-50 | 23.6M | strong + background swap | 92.81 | 30.4 | 62.4 | 28.8 | 20.8 |
| DeiT-S (sup.) | 21.7M | standard aug. | 98.00 | 26.4 | 71.6 | 22.2 | 11.3 |
| DeiT-S (sup.) | 21.7M | strong + background swap | 94.86 | 35.1 | 59.8 | 31.2 | 9.4 |
| ViT-S DINO (self-sup.) | 21.7M | standard aug. | 97.38 | 18.2 | 79.2 | 15.1 | 18.1 |
| ViT-S DINO (self-sup.) | 21.7M | strong + background swap | 93.73 | 26.5 | 67.2 | 24.7 | 11.2 |

## 2. Paired comparisons on the field test set

_Difference in field accuracy (points), per-image correctness, 95% CI and two-sided p from 5,000 paired bootstrap resamples of the 2,087 field images (p = 0.0002 is the resolution limit, i.e. no resample crossed zero). This captures image sampling noise, not training-seed variance._

| Comparison | Δ field acc | 95% CI | p |
|---|---|---|---|
| ResNet-50: strong + background swap − standard | +7.5 | [+5.4, +9.5] | 0.0002 |
| DeiT-S (sup.): strong + background swap − standard | +8.7 | [+6.8, +10.6] | 0.0002 |
| ViT-S DINO (self-sup.): strong + background swap − standard | +8.3 | [+6.4, +10.3] | 0.0002 |
| [base] DeiT-S − ResNet-50 | +3.5 | [+1.7, +5.3] | 0.0002 |
| [base] ViT-S DINO − DeiT-S (same architecture) | -8.2 | [-9.9, -6.4] | 0.0002 |
| [bgswap] DeiT-S − ResNet-50 | +4.7 | [+2.8, +6.7] | 0.0002 |
| [bgswap] ViT-S DINO − DeiT-S (same architecture) | -8.5 | [-10.5, -6.6] | 0.0002 |

## 3. Calibration in the field

_Temperature T fitted on lab validation data (what a practitioner can do) vs. on the 462 field-dev images._

| Backbone | Training aug. | Lab ECE | Field ECE | Field ECE, T from lab | Field ECE, T from field-dev | Mean field confidence | Field acc |
|---|---|---|---|---|---|---|---|
| ResNet-50 | standard aug. | 14.8 | 35.9 | 55.6 | 5.4 | 58.8 | 22.9 |
| ResNet-50 | strong + background swap | 9.0 | 20.8 | 38.2 | 4.6 | 51.2 | 30.4 |
| DeiT-S (sup.) | standard aug. | 10.1 | 11.3 | 33.8 | 2.7 | 37.6 | 26.4 |
| DeiT-S (sup.) | strong + background swap | 12.4 | 9.4 | 32.2 | 5.1 | 44.5 | 35.1 |
| ViT-S DINO (self-sup.) | standard aug. | 14.7 | 18.1 | 48.8 | 1.9 | 36.3 | 18.2 |
| ViT-S DINO (self-sup.) | strong + background swap | 13.1 | 11.2 | 35.0 | 5.0 | 37.3 | 26.5 |

## 4. Test-time adaptation on the field stream (seed 0)

_No test labels used. BN = re-estimate BatchNorm statistics per test batch (64 images). TENT = entropy minimisation on normalisation-layer parameters, one online pass; its learning rate (1e-5, 1e-4, 1e-3) was chosen on field-dev only and then applied once to field-test._

| Backbone | Training aug. | Source | BN re-estimation | TENT | TENT lr |
|---|---|---|---|---|---|
| ResNet-50 | standard aug. | 22.9 | 25.1 | 25.1 | 1e-05 |
| ResNet-50 | strong + background swap | 30.4 | 32.3 | 32.7 | 0.001 |
| DeiT-S (sup.) | standard aug. | 26.4 | – | 26.3 | 1e-05 |
| DeiT-S (sup.) | strong + background swap | 35.1 | – | 32.4 | 0.001 |
| ViT-S DINO (self-sup.) | standard aug. | 18.2 | – | 18.2 | 1e-05 |
| ViT-S DINO (self-sup.) | strong + background swap | 26.5 | – | 26.6 | 1e-05 |
