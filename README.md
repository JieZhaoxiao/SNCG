# SNCG

Official Repository for Paper: **Improving Adversarial Transferability with Shared Negative-Class Guidance**

## 🚀 Environment Setup

Since our mechanisms are built upon established frameworks, please follow the original setup instructions:

- **Image Classification:** Refer to the official [TransferAttack](https://github.com/Trustworthy-AI-Group/TransferAttack) repository for dependency and dataset setup.

## 🧭 Overview

![Figure 4. Overview of the SNCG framework](overview.png)

## 📁 Dataset

ImageNet-compatible Dataset. We have downloaded and stored the images in *./data/images*. Labels are in `./data/labels.csv`.

## 📊 Evaluate Adversarial Examples

We have provided the adversarial examples crafted using ResNet-50 as the surrogate in *./output*.

- `MI-FGSM_Res-50`
- `MI-FGSM+NCG_Res-50`
- `MI-FGSM+Ours_Res-50`
- `MFI_Res-50`
- `MFI+NCG_Res-50`
- `MFI+Ours_Res-50`
- `SID_Res-50`
- `SID+NCG_Res-50`
- `SID+Ours_Res-50`

To evaluate a bundled set of adversarial examples, run the command below with `--images` set to the corresponding directory under `output/`.

```bash
python -m SNCG evaluate --images "output/MI-FGSM+Ours_Res-50" \
  --weights ../weights.local.json --gpu 0 --batch 16 \
  --report ../sncg_evaluation.json
```

## 🛠️ Craft Adversarial Examples

### TransferAttack (Image Classification)

In the `api/` folder, copy `.env.example` to `.env` and fill in `API_BASE_URL`, `API_MODEL`, and `API_KEY`. Load `api/.env` before preparing candidates as shown below. See the [paper prompt](api/prompt.txt).

**Running an Attack Example:** Assuming you are in the repository root directory with properly configured datasets, run:

```bash
# Select shared negative classes from clean images using an MLLM
set -a
. ./api/.env
set +a
python api/generate_candidates.py --data-root data --output api/api_candidates.local.json

# MI-FGSM
python -m SNCG generate --variant base --attack mifgsm --source Res-50 \
  --weights ../weights.local.json --gpu 0 --batch 16 \
  --output-dir "../sncg_runs/MI-FGSM_Res-50"

# MI-FGSM + NCG
python -m NCG generate --attack mifgsm --source Res-50 \
  --weights ../weights.local.json --gpu 0 --batch 16 \
  --output-dir "../sncg_runs/MI-FGSM+NCG_Res-50"

# MI-FGSM + SNCG
python -m SNCG generate --attack mifgsm --source Res-50 \
  --weights ../weights.local.json --gpu 0 --batch 16 \
  --candidates api/api_candidates.local.json \
  --output-dir "../sncg_runs/MI-FGSM+Ours_Res-50"

# PGN + SNCG
python -m SNCG generate --attack pgn --source Res-50 \
  --weights ../weights.local.json --gpu 0 --batch 16 \
  --candidates api/api_candidates.local.json \
  --output-dir "../sncg_runs/PGN+Ours_Res-50"
```

To plug SNCG into another supported base method, change `--attack` and reuse the same candidate file.

## 🙏 Acknowledgements

We would like to thank the authors of the following works, which significantly facilitated our research and codebase construction.

- [TransferAttack](https://github.com/Trustworthy-AI-Group/TransferAttack)
- [MDCS_attack](https://github.com/AndssY/MDCS_attack)
- [NCG](https://ieeexplore.ieee.org/document/11316452)
