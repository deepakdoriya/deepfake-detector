# Deepfake Detector Evaluation Report

- **Ensemble Weight:** `CNN=0.65`, `ViT=0.35`

## 1. Held-Out Manifest Test Split (FF++ & StyleGAN-140k)
| Subset | Model | Samples | Accuracy | ROC-AUC | F1 |
|---|---|---:|---:|---:|---:|
| Overall Test | CNN | 12392 | 0.9779 | 0.9957 | 0.9852 |
| Overall Test | VIT | 12392 | 0.4388 | 0.4564 | 0.5195 |
| Overall Test | ENSEMBLE | 12392 | 0.9773 | 0.9816 | 0.9848 |
| Source: ff_c23 | CNN | 8392 | 0.9691 | 0.9884 | 0.9821 |
| Source: ff_c23 | VIT | 8392 | 0.4041 | 0.5119 | 0.5126 |
| Source: ff_c23 | ENSEMBLE | 8392 | 0.9684 | 0.9546 | 0.9817 |
| Source: stylegan_140k | CNN | 4000 | 0.9962 | 0.9997 | 0.9962 |
| Source: stylegan_140k | VIT | 4000 | 0.5115 | 0.5210 | 0.5363 |
| Source: stylegan_140k | ENSEMBLE | 4000 | 0.9960 | 0.9987 | 0.9960 |

## 2. Per-Method Accuracy on Test Split
| Method | Class | Samples | CNN Acc | ViT Acc | Ensemble Acc |
|---|---|---:|---:|---:|---:|
| DeepFakeDetection | Fake | 1192 | 0.9992 | 0.3255 | 0.9992 |
| Deepfakes | Fake | 1200 | 0.9950 | 0.4433 | 0.9942 |
| FFHQ | Real | 2000 | 0.9975 | 0.4580 | 0.9970 |
| Face2Face | Fake | 1200 | 0.9842 | 0.3800 | 0.9825 |
| FaceShifter | Fake | 1200 | 0.9925 | 0.3883 | 0.9917 |
| FaceSwap | Fake | 1200 | 0.9958 | 0.1858 | 0.9950 |
| NeuralTextures | Fake | 1200 | 0.9617 | 0.4708 | 0.9575 |
| StyleGAN | Fake | 2000 | 0.9950 | 0.5650 | 0.9950 |
| original | Real | 1200 | 0.8558 | 0.6342 | 0.8592 |

## 3. Unseen Cross-Dataset Benchmark: Celeb-DF v2
- **Evaluated:** `518/518` videos (`0` skipped with 0 detected faces)
| Pooling | Model | Accuracy | ROC-AUC | F1 | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| top_k_mean | CNN | 0.6834 | 0.8394 | 0.8057 | 0.6746 | 1.0000 |
| top_k_mean | VIT | 0.5927 | 0.6104 | 0.6817 | 0.6997 | 0.6647 |
| top_k_mean | ENSEMBLE | 0.6892 | 0.7497 | 0.8081 | 0.6794 | 0.9971 |
| mean | CNN | 0.7452 | 0.8609 | 0.8350 | 0.7261 | 0.9824 |
| mean | VIT | 0.4382 | 0.5685 | 0.3279 | 0.7634 | 0.2088 |
| mean | ENSEMBLE | 0.7722 | 0.8169 | 0.8472 | 0.7569 | 0.9618 |
| max | CNN | 0.6680 | 0.6999 | 0.7981 | 0.6641 | 1.0000 |
| max | VIT | 0.6371 | 0.6359 | 0.7558 | 0.6767 | 0.8559 |
| max | ENSEMBLE | 0.6699 | 0.7378 | 0.7991 | 0.6654 | 1.0000 |

## 4. Social-Media Compression Stress Test (Stratified Test Sample)
| Compression | Model | Samples | Accuracy | ROC-AUC | F1 |
|---|---|---:|---:|---:|---:|
| raw_png | CNN | 999 | 0.9760 | 0.9974 | 0.9839 |
| raw_png | VIT | 999 | 0.4344 | 0.4766 | 0.5066 |
| raw_png | ENSEMBLE | 999 | 0.9750 | 0.9766 | 0.9832 |
| jpeg_q85 | CNN | 999 | 0.9730 | 0.9934 | 0.9819 |
| jpeg_q85 | VIT | 999 | 0.4214 | 0.4721 | 0.4745 |
| jpeg_q85 | ENSEMBLE | 999 | 0.9730 | 0.9758 | 0.9818 |
| jpeg_q65 | CNN | 999 | 0.9610 | 0.9898 | 0.9738 |
| jpeg_q65 | VIT | 999 | 0.3744 | 0.4462 | 0.3854 |
| jpeg_q65 | ENSEMBLE | 999 | 0.9600 | 0.9557 | 0.9731 |
| jpeg_q45 | CNN | 999 | 0.9399 | 0.9834 | 0.9596 |
| jpeg_q45 | VIT | 999 | 0.3423 | 0.4366 | 0.3206 |
| jpeg_q45 | ENSEMBLE | 999 | 0.9459 | 0.9589 | 0.9634 |
