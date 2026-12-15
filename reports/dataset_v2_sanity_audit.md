# Dataset v2 Pre-Training Sanity Audit

- **Total crops:** `69,456` | **Split overlap check:** **PASSED (0 leaked `group_id`s)**

## 1. Split & Class Balance
| Split | Source | Real (0) | Fake (1) | Fake Ratio | Wide-Margin (0.60) % |
|---|---|---:|---:|---:|---:|
| test | ff_c23 | 2,250 | 2,250 | 50.0% | 0.0% |
| test | openfake | 62 | 1,529 | 96.1% | 14.7% |
| test | stylegan_140k | 1,498 | 1,500 | 50.0% | 15.2% |
| test | wild_deepfake | 840 | 2,300 | 73.2% | 0.0% |
| train | ff_c23 | 10,497 | 10,496 | 50.0% | 0.0% |
| train | openfake | 3,420 | 4,709 | 57.9% | 15.7% |
| train | stylegan_140k | 7,999 | 8,000 | 50.0% | 15.1% |
| train | wild_deepfake | 1,200 | 1,200 | 50.0% | 0.0% |
| val | ff_c23 | 2,250 | 2,250 | 50.0% | 0.0% |
| val | openfake | 897 | 909 | 50.3% | 14.5% |
| val | stylegan_140k | 1,500 | 1,500 | 50.0% | 14.4% |
| val | wild_deepfake | 200 | 200 | 50.0% | 0.0% |

## 2. Train Sharpness (Laplacian Var) & Pre-Crop Resolution Parity
| Source | Label | Crops | Sampled Lap Med (p10..p90) | Median Orig Size |
|---|---|---:|---|---|
| ff_c23 | Real (0) | 10,497 | 53.8 (16.9..148.3) | n/a |
| ff_c23 | Fake (1) | 10,496 | 48.4 (15.1..137.4) | n/a |
| openfake | Real (0) | 3,420 | 76.9 (15.1..409.0) | 897x865 |
| openfake | Fake (1) | 4,709 | 99.0 (18.0..556.4) | 1024x1024 |
| stylegan_140k | Real (0) | 7,999 | 347.2 (179.2..698.1) | 256x256 |
| stylegan_140k | Fake (1) | 8,000 | 319.1 (159.4..608.3) | 256x256 |
| wild_deepfake | Real (0) | 1,200 | 18.7 (4.9..84.6) | 224x224 |
| wild_deepfake | Fake (1) | 1,200 | 21.7 (9.3..85.5) | 224x224 |
