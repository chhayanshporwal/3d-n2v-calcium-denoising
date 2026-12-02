# AI4Life 2025: Self-Supervised 3D Calcium Imaging Denoising (Noise2Void)

This repository contains the archived **Global Rank 2** submission for the **AI4Life Calcium Imaging Denoising Challenge 2025 (AI4Life-CIDC25)**. The goal is to remove noise from 3D calcium imaging sequences `(Time, Height, Width)` while preserving neuronal spatial morphology and temporal fluorescence dynamics.

## 🏆 Official Challenge Results

Official leaderboard results are published on the [AI4Life-CIDC25 Challenge Results](https://ai4life-cidc25.grand-challenge.org/challenge-results/) page:

| Evaluation Track | Rank | Algorithm | Result (stSNR) |
| :--- | :---: | :--- | :---: |
| **Final Submission: Content Generalisation** | **2nd** | `Noise2Void 3D` | **21.18** |
| **Final Submission: Noise Level Generalisation** | **2nd** | `Noise2Void 3D` | **15.59** |

## 🧠 Approach: 3D Noise2Void (Self-Supervised)

Because the challenge task is **unsupervised denoising**—with no clean ground-truth targets available during training—this solution uses **Noise2Void (N2V)**, a self-supervised blind-spot training scheme.

### Key Features
* **3D U-Net Architecture:** Processes calcium imaging stacks as 3D volumes `(Time, Height, Width)` to preserve temporal consistency (`tSNR`) alongside spatial detail (`sSNR`).
* **Blind-Spot Training:** Masks random pixels and replaces them with neighboring values, forcing the network to predict each masked pixel's intensity from its spatiotemporal neighborhood without learning the identity mapping for independent pixel noise.
* **Sliding Window Inference:** Processes large volumes in overlapping 3D tiles (`(32, 128, 128)` with `(4, 16, 16)` overlap) to prevent boundary artifacts and fit within container GPU/host memory limits.
* **Robust Normalization:** Applies 3rd–97th percentile intensity scaling per volume/patch to handle outliers typical in fluorescence microscopy.

## 🔍 Qualitative Residual Analysis

Because clean ground truth was not available during training, model convergence and structural fidelity were verified through qualitative residual analysis using `dev_scripts/check_residual.py` and `dev_scripts/generate_proof.py` (producing `proof_of_work.png`):

![Denoising Results](proof_of_work.png)

* **Left:** Noisy Input (raw microscopy frame)
* **Center:** Denoised Output (background noise suppressed, neuronal structures preserved)
* **Right:** Residual (`Input - Denoised`, confirming high-frequency noise removal without structural leakage)

## 🛠️ Repository Structure

* `Dockerfile`: Reproducible Grand Challenge container environment (Python 3.9, PyTorch).
* `process.py`: Grand Challenge inference entrypoint. Handles volume I/O, percentile normalization, overlapping 3D sliding-window inference, and TIFF metadata output.
* `train.ipynb`: Noise2Void training notebook configured for up to `EPOCHS = 100` on a Kaggle T4 GPU.
* `best_model_n2v.pth`: Submitted model weights checkpoint selected at **Epoch 50** based on residual convergence.
* `requirements.txt`: Python package dependencies for the container image.
* `proof_of_work.png`: Side-by-side input, denoised output, and residual visualization.
* `dev_scripts/`: Local diagnostic and visualization utilities:
  * `dev_scripts/check_residual.py`: Visualizes input, denoised crop, and residual (`--input`, `--model`).
  * `dev_scripts/generate_proof.py`: Saves the side-by-side comparison figure (`--input`, `--model`, `--output`).
  * `dev_scripts/visual_check.py`: Quick before/after visual inspection on a 3D center crop (`--input`, `--model`).
  * `dev_scripts/validate.py`: Local diagnostic stSNR estimator on paired noisy/clean folders (`--noisy-dir`, `--clean-dir`, `--model`); official rankings were evaluated by the Grand Challenge harness.

## 🚀 Usage (Docker)

To build and run this container locally:

```bash
# Build
docker build -t calcium-denoiser .

# Run (Mounting input/output directories)
docker run --rm \
    -v /path/to/local/input:/input \
    -v /path/to/local/output:/output \
    calcium-denoiser
```
