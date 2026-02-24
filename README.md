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

## 🚀 Execution & Methodology

### 1. Data Processing
Data extraction from the ArduIMU+ V2 and `Vicon` motion capture system `.mat` files carries over from P1a. The raw data includes a \(3\times3\) rotation matrix alongside the synchronized timestamps. *(Note: Actual dataset files are ignored natively in the repo to save space).*

### 2. Algorithmic Breakdown
The framework explores non-linear orientation techniques:
- **Sigma Point Generation:** Selecting deterministic sample points around the current state estimate representing the covariance matrix.
- **Process Model (Prediction):** Updating the sigma point attitude states using rotational quaternions via the incoming gyroscope data.
- **Measurement Model (Update):** Projecting these states into expected accelerometer and magnetometer measurements to fuse with the actual sensor readings, rectifying the prediction via Kalman Gain.
- **Ground Truth Validation:** The calculated orientation (roll, pitch, yaw) curves are directly compared against the `Vicon` validation curves, benchmarking against the prior Madgwick baseline.

---

## 📁 Repository Structure

```text
RBE595-UKF-Attitude-Estimation-P1b/
├── Code/                  # Extraction processing and UKF Python algorithms
├── Data/                  # (Gitignored) Testing and Training sets for IMU and Vicon
├── IMUParams.mat          # (Gitignored) Calibration matrices for Accelerometer Biases
├── Report.pdf             # Exhaustive mathematical formulation and resulting plots
├── assets/                # Rendered graphs profiling convergence against truth
└── README.md              # Project overview
```
