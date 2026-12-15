# Deepfake Detector v2 Evaluation Report

- **CNN:** `convnext_tiny.in12k_ft_in1k` (cal th=`0.510`)
- **ViT:** `vit_small_patch16_224.augreg_in21k_ft_in1k` (cal th=`0.600`) | **Ensemble Weight:** `CNN=0.65`, `ViT=0.35`

## 1. Held-Out Manifest Test Split (Calibrated Thresholds)
| Subset | Model | Samples | Accuracy | ROC-AUC | F1 | Specificity (Real) |
|---|---|---:|---:|---:|---:|---:|
| Overall (cal) | CNN | 12229 | 0.8032 | 0.8949 | 0.8228 | 0.9105 |
| Overall (cal) | VIT | 12229 | 0.8199 | 0.9245 | 0.8390 | 0.9222 |
| Overall (cal) | ENSEMBLE | 12229 | 0.8127 | 0.9274 | 0.8304 | 0.9318 |
| Overall (0.50) | CNN | 12229 | 0.8037 | 0.8949 | 0.8236 | 0.9082 |
| Overall (0.50) | VIT | 12229 | 0.8283 | 0.9245 | 0.8493 | 0.9060 |
| Overall (0.50) | ENSEMBLE | 12229 | 0.8166 | 0.9274 | 0.8354 | 0.9234 |
| Source: ff_c23 | CNN | 4500 | 0.8976 | 0.9617 | 0.8987 | 0.8862 |
| Source: ff_c23 | VIT | 4500 | 0.9024 | 0.9623 | 0.9016 | 0.9111 |
| Source: ff_c23 | ENSEMBLE | 4500 | 0.9140 | 0.9728 | 0.9141 | 0.9129 |
| Source: openfake | CNN | 1591 | 0.4645 | 0.7094 | 0.6169 | 0.8548 |
| Source: openfake | VIT | 1591 | 0.5317 | 0.7074 | 0.6820 | 0.7581 |
| Source: openfake | ENSEMBLE | 1591 | 0.4676 | 0.7188 | 0.6200 | 0.8548 |
| Source: stylegan_140k | CNN | 2998 | 0.9817 | 0.9970 | 0.9817 | 0.9786 |
| Source: stylegan_140k | VIT | 2998 | 0.9813 | 0.9969 | 0.9814 | 0.9766 |
| Source: stylegan_140k | ENSEMBLE | 2998 | 0.9857 | 0.9994 | 0.9857 | 0.9840 |
| Source: wild_deepfake | CNN | 3140 | 0.6691 | 0.7925 | 0.7265 | 0.8583 |
| Source: wild_deepfake | VIT | 3140 | 0.6933 | 0.8264 | 0.7506 | 0.8667 |
| Source: wild_deepfake | ENSEMBLE | 3140 | 0.6774 | 0.8371 | 0.7308 | 0.8952 |

## 2. WildDeepfake Official Test — Clip Level
| Threshold Mode | Model | Clips | Accuracy | ROC-AUC | F1 | Specificity (Real) |
|---|---|---:|---:|---:|---:|---:|
| fixed_0.5 | CNN | 157 | 0.7197 | 0.8735 | 0.7708 | 0.9286 |
| fixed_0.5 | VIT | 157 | 0.7962 | 0.9116 | 0.8416 | 0.9524 |
| fixed_0.5 | ENSEMBLE | 157 | 0.7580 | 0.9104 | 0.8061 | 0.9524 |
| calibrated | CNN | 157 | 0.7070 | 0.8735 | 0.7579 | 0.9286 |
| calibrated | VIT | 157 | 0.6624 | 0.9116 | 0.7072 | 0.9524 |
| calibrated | ENSEMBLE | 157 | 0.7389 | 0.9104 | 0.7876 | 0.9524 |

## 3. Per-Method Accuracy on Test Split (Calibrated)
| Method | Class | Samples | CNN Acc | ViT Acc | Ensemble Acc |
|---|---|---:|---:|---:|---:|
| Deepfakes | Fake | 450 | 0.9556 | 0.9600 | 0.9600 |
| FFHQ | Real | 1498 | 0.9786 | 0.9766 | 0.9840 |
| Face2Face | Fake | 450 | 0.9133 | 0.9133 | 0.9244 |
| FaceShifter | Fake | 450 | 0.9378 | 0.9267 | 0.9444 |
| FaceSwap | Fake | 450 | 0.9533 | 0.9444 | 0.9578 |
| NeuralTextures | Fake | 450 | 0.7844 | 0.7244 | 0.7889 |
| StyleGAN | Fake | 1500 | 0.9847 | 0.9860 | 0.9873 |
| aurora-20-1-25 | Fake | 9 | 0.5556 | 0.6667 | 0.6667 |
| docci | Real | 22 | 0.6364 | 0.5455 | 0.6364 |
| ernie-image | Fake | 17 | 0.7059 | 0.6471 | 0.7059 |
| ernie-image-turbo | Fake | 40 | 0.7000 | 0.7250 | 0.6750 |
| flux.2-klein-9b | Fake | 464 | 0.2845 | 0.3901 | 0.2823 |
| frames-23-1-25 | Fake | 3 | 0.0000 | 0.3333 | 0.0000 |
| gpt-image-1.5 | Fake | 163 | 0.4969 | 0.5767 | 0.5215 |
| gpt-image-2 | Fake | 17 | 0.7059 | 0.6471 | 0.5294 |
| halfmoon-4-4-25 | Fake | 2 | 0.5000 | 0.5000 | 0.5000 |
| ideogram-2.0 | Fake | 4 | 0.2500 | 0.5000 | 0.2500 |
| imagenet | Real | 40 | 0.9750 | 0.8750 | 0.9750 |
| lumina-17-2-25 | Fake | 4 | 1.0000 | 1.0000 | 1.0000 |
| midjourney-7 | Fake | 103 | 0.6408 | 0.6602 | 0.6505 |
| nano-banana-pro | Fake | 8 | 0.6250 | 0.5000 | 0.5000 |
| original | Real | 2250 | 0.8862 | 0.9111 | 0.9129 |
| recraft-v2 | Fake | 1 | 1.0000 | 0.0000 | 1.0000 |
| recraft-v3 | Fake | 15 | 0.0000 | 0.4667 | 0.0667 |
| seedream-v5.0 | Fake | 17 | 0.6471 | 0.7059 | 0.7647 |
| sora-2 | Fake | 12 | 0.5000 | 0.6667 | 0.6667 |
| veo-3 | Fake | 69 | 0.6377 | 0.6087 | 0.6232 |
| wan-video-2.5 | Fake | 38 | 0.8158 | 0.8947 | 0.8158 |
| wild_fake | Fake | 2300 | 0.6000 | 0.6300 | 0.5978 |
| wild_real | Real | 840 | 0.8583 | 0.8667 | 0.8952 |
| z-image-turbo | Fake | 543 | 0.4530 | 0.5230 | 0.4549 |

## 4. Blind Benchmark: Celeb-DF v2
- **Evaluated:** `518/518` videos (`0` skipped)

### Celeb-DF v2 (Calibrated Threshold)
| Pooling | Model | Accuracy | ROC-AUC | F1 | Real Specificity | Fake Recall |
|---|---|---:|---:|---:|---:|---:|
| mean | CNN | 0.7008 | 0.8770 | 0.7197 | 0.9213 | 0.5853 |
| mean | VIT | 0.6409 | 0.8439 | 0.6423 | 0.9270 | 0.4912 |
| mean | ENSEMBLE | 0.6931 | 0.8873 | 0.7061 | 0.9438 | 0.5618 |
| top_k_mean | CNN | 0.8224 | 0.8724 | 0.8697 | 0.6685 | 0.9029 |
| top_k_mean | VIT | 0.7780 | 0.8427 | 0.8301 | 0.6854 | 0.8265 |
| top_k_mean | ENSEMBLE | 0.8205 | 0.8895 | 0.8626 | 0.7472 | 0.8588 |
| max | CNN | 0.7529 | 0.8469 | 0.8380 | 0.3315 | 0.9735 |
| max | VIT | 0.7510 | 0.8184 | 0.8318 | 0.3933 | 0.9382 |
| max | ENSEMBLE | 0.7703 | 0.8715 | 0.8461 | 0.4045 | 0.9618 |

### Celeb-DF v2 (Fixed 0.50 Threshold)
| Pooling | Model | Accuracy | ROC-AUC | F1 | Real Specificity | Fake Recall |
|---|---|---:|---:|---:|---:|---:|
| mean | CNN | 0.7046 | 0.8770 | 0.7253 | 0.9157 | 0.5941 |
| mean | VIT | 0.6911 | 0.8439 | 0.7163 | 0.8764 | 0.5941 |
| mean | ENSEMBLE | 0.7181 | 0.8873 | 0.7393 | 0.9270 | 0.6088 |
| top_k_mean | CNN | 0.8185 | 0.8724 | 0.8672 | 0.6573 | 0.9029 |
| top_k_mean | VIT | 0.7954 | 0.8427 | 0.8503 | 0.6236 | 0.8853 |
| top_k_mean | ENSEMBLE | 0.8224 | 0.8895 | 0.8686 | 0.6854 | 0.8941 |
| max | CNN | 0.7510 | 0.8469 | 0.8369 | 0.3258 | 0.9735 |
| max | VIT | 0.7375 | 0.8184 | 0.8274 | 0.3146 | 0.9588 |
| max | ENSEMBLE | 0.7548 | 0.8715 | 0.8382 | 0.3483 | 0.9676 |

## 5. Zero-Shot OOD Fake Recall: FF++ DeepFakeDetection (Excluded From Train/Val)
- `n=100` videos | CNN recall=0.4400 (mean fake=0.4812) | ViT recall=0.3000 | Ensemble recall=0.3900

## 6. Social-Media Compression Stress Test (Calibrated)
| Compression | Model | Samples | Accuracy | ROC-AUC | F1 |
|---|---|---:|---:|---:|---:|
| raw_png | CNN | 1000 | 0.8140 | 0.9030 | 0.8339 |
| raw_png | VIT | 1000 | 0.8290 | 0.9300 | 0.8493 |
| raw_png | ENSEMBLE | 1000 | 0.8230 | 0.9356 | 0.8404 |
| jpeg_q85 | CNN | 1000 | 0.8200 | 0.8940 | 0.8407 |
| jpeg_q85 | VIT | 1000 | 0.8180 | 0.9200 | 0.8392 |
| jpeg_q85 | ENSEMBLE | 1000 | 0.8210 | 0.9294 | 0.8409 |
| jpeg_q65 | CNN | 1000 | 0.7920 | 0.8868 | 0.8149 |
| jpeg_q65 | VIT | 1000 | 0.8120 | 0.9100 | 0.8321 |
| jpeg_q65 | ENSEMBLE | 1000 | 0.7950 | 0.9144 | 0.8158 |
| jpeg_q45 | CNN | 1000 | 0.7780 | 0.8736 | 0.7985 |
| jpeg_q45 | VIT | 1000 | 0.7910 | 0.8997 | 0.8112 |
| jpeg_q45 | ENSEMBLE | 1000 | 0.7890 | 0.9071 | 0.8070 |

## 7. Manual Scratch Portrait Check
| Sample | Detected Faces | CNN Fake | ViT Fake | Ensemble Fake |
|---|---:|---:|---:|---:|
| StyleGAN portrait (Fake) | 1 | 0.9487 | 0.9561 | 0.9513 |
| StyleGAN portrait (Fake, m=0.60) | 1 | 0.9478 | 0.9541 | 0.95 |
| Real selfie clean (Real) | 1 | 0.0634 | 0.0332 | 0.0528 |
| Real small/blurred selfie (Real) | 1 | 0.0527 | 0.0465 | 0.0505 |
