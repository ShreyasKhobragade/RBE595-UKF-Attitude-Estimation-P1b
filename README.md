<div align="center">
  
# Non-stinky Unscented Kalman Filter for Attitude Estimation (P1b)
### Hands-On Aerial Robotics [RBE595]

[![Filter](https://img.shields.io/badge/Filter-UKF-orange.svg)](#)
[![Sensor Fusion](https://img.shields.io/badge/Sensor%20Fusion-IMU-blue.svg)](#)
[![Framework](https://img.shields.io/badge/Language-Python-green.svg)](#)

*Implementation of a non-linear Unscented Kalman Filter (UKF) to accurately track three-dimensional orientation from IMU sensor data.*

</div>

---

## 📖 Overview

This repository holds Project 1b (P1b) of the *Hands-On Aerial Robotics* course. Building directly upon the data processing and basic estimation from Project 1a, this project steps into advanced non-linear estimation by implementing the **Unscented Kalman Filter (UKF)** algorithm.

### Why Unscented Kalman Filter?
Unlike the Extended Kalman Filter (EKF) which utilizes mathematical Jacobians (first-order approximations) to approximate non-linear functions, the UKF captures the probabilistic distribution of the state directly. It deterministically selects a set of "sigma points" that capture the true mean and covariance of the state perfectly to the 2nd order (Taylor series expansion) for any non-linearity.
- Avoids the computational headache of Jacobian derivations.
- Delivers highly robust attitude tracking during complex and rapid quadrotor maneuvers where linear approximations fail.

---

## 🚀 Quick Start & Execution

### Requirements

```bash
pip install numpy scipy matplotlib
# Optional for videos: pip install ffmpeg-python
```

### Usage

```bash
# Open Code directory
cd Code/

# Training mode (with ground truth)
python Wrapper.py train

# Testing mode (no ground truth)  
python Wrapper.py test

# Add --video flag for 3D animations
python Wrapper.py train --video
```

### Outputs

- **Plots:** `./Code/plots/Dataset_{idx}_{mode}_orientation_results.png`
- **Videos:** `./Code/outputs/{mode}_animation_dataset_{idx}_{mode}.mp4` (with `--video`)
- **Metrics:** RMSE error analysis (training mode only)

> **Note:** The code will automatically create the output folders if they are not found.

---

## 📁 Repository Structure

```text
RBE595-UKF-Attitude-Estimation-P1b/
├── Code/                  # Extraction processing and UKF Python algorithms
│   └── Wrapper.py         # Main execution script
├── Data/                  # (Gitignored) Testing and Training sets for IMU and Vicon
├── IMUParams.mat          # (Gitignored) Calibration matrices for Accelerometer Biases
├── Report.pdf             # Exhaustive mathematical formulation and resulting plots
├── assets/                # Rendered graphs profiling convergence against truth
└── README.md              # Project overview
```
