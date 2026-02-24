#!/usr/bin/env python3
"""
IMU Attitude Estimation - Clean Functional Implementation
Supports both training and testing modes via command line arguments.

Usage:
    python imu_attitude.py train [--video]
    python imu_attitude.py test [--video]
"""

import os
import sys
import argparse
import glob
import numpy as np
from scipy import io
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
import matplotlib.animation as animation
from rotplot import rotplot


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def is_valid_rotation_matrix(R_mat, tol=1e-3):
    """Check if a matrix is a valid rotation matrix."""
    if not R_mat.shape == (3, 3):
        return False
    if np.any(np.isnan(R_mat)) or np.any(np.isinf(R_mat)):
        return False
    
    Rt = np.transpose(R_mat)
    should_be_identity = np.dot(Rt, R_mat)
    I = np.identity(3)
    error = np.linalg.norm(I - should_be_identity)
    det = np.linalg.det(R_mat)
    
    return error < tol and abs(det - 1.0) < tol


def normalize_vector(vector):
    """Normalize a vector to unit length."""
    return vector / np.linalg.norm(vector)


def skew_symmetric_matrix(vector):
    """Create skew-symmetric matrix from a vector."""
    return np.array([
        [0, -vector[2], vector[1]],
        [vector[2], 0, -vector[0]],
        [-vector[1], vector[0], 0]
    ])


def calculate_rmse_errors(estimated_orientations, ground_truth_orientations):
    """Calculate Root Mean Square Error between estimated and ground truth orientations."""
    return np.sqrt(np.mean((estimated_orientations - ground_truth_orientations)**2, axis=1))


# =============================================================================
# DATA LOADING AND SYNCHRONIZATION
# =============================================================================

def synchronize_data_with_slerp(imu_ts, vicon_ts, vicon_rotmat):
    """Synchronize Vicon data with IMU timestamps using Slerp interpolation."""
    # Find the overlapping time range
    vicon_start, vicon_end = vicon_ts[0].min(), vicon_ts[0].max()
    imu_start, imu_end = imu_ts[0].min(), imu_ts[0].max()
    
    print(f"Vicon time range: {vicon_start:.3f} to {vicon_end:.3f}")
    print(f"IMU time range: {imu_start:.3f} to {imu_end:.3f}")
    
    common_start = max(vicon_start, imu_start)
    common_end = min(vicon_end, imu_end)
    
    print(f"Common time range: {common_start:.3f} to {common_end:.3f}")
    
    # Filter IMU timestamps to only include those within Vicon range
    valid_imu_mask = (imu_ts[0] >= common_start) & (imu_ts[0] <= common_end)
    valid_imu_times = imu_ts[0][valid_imu_mask]
    valid_imu_indices = np.where(valid_imu_mask)[0]
    
    print(f"Using {len(valid_imu_times)} out of {len(imu_ts[0])} IMU timestamps")
    
    if len(valid_imu_times) == 0:
        raise ValueError("No overlapping timestamps found between IMU and Vicon data!")
    
    # Convert all Vicon rotation matrices to a single scipy Rotation object
    vicon_matrices = np.transpose(vicon_rotmat, (2, 0, 1))  # Reshape from (3,3,M) to (M,3,3)
    
    # Filter out invalid rotation matrices
    valid_indices = []
    valid_matrices = []
    for i, mat in enumerate(vicon_matrices):
        if is_valid_rotation_matrix(mat):
            valid_indices.append(i)
            valid_matrices.append(mat)
    
    if len(valid_indices) < 2:
        raise ValueError("Not enough valid rotation matrices for Slerp interpolation.")
    
    # Update vicon_ts and rotation matrices
    vicon_ts_filtered = vicon_ts[0][valid_indices]
    vicon_rotations = R.from_matrix(valid_matrices)    
    
    # Create Slerp interpolator
    slerp = Slerp(vicon_ts_filtered, vicon_rotations)
    
    # Interpolate only for valid IMU timestamps
    interpolated_rotations = slerp(valid_imu_times)
    
    # Initialize output arrays for all IMU timestamps
    vicon_rotmat_synced = np.zeros((3, 3, len(imu_ts[0])))
    vicon_rpy_synced = np.zeros((3, len(imu_ts[0])))
    
    # Fill in the interpolated values at valid indices
    interpolated_matrices = interpolated_rotations.as_matrix()  # Shape: (valid_N, 3, 3)
    
    for idx, valid_idx in enumerate(valid_imu_indices):
        vicon_rotmat_synced[:, :, valid_idx] = interpolated_matrices[idx]
        
        # Convert to euler angles (ZYX order)
        euler = interpolated_rotations[idx].as_euler('ZYX', degrees=False)
        # Reorder to match the original mat_to_angle function output [roll, pitch, yaw]
        vicon_rpy_synced[:, valid_idx] = [euler[2], euler[1], euler[0]]  # [X, Y, Z] = [roll, pitch, yaw]
    
    # For timestamps outside the range, use extrapolation (nearest neighbor)
    if len(valid_imu_indices) < len(imu_ts[0]):
        print("Extrapolating for timestamps outside Vicon range...")
        
        first_valid_idx = valid_imu_indices[0]
        last_valid_idx = valid_imu_indices[-1]
        
        # Extrapolate before and after the range
        for i in range(first_valid_idx):
            vicon_rotmat_synced[:, :, i] = vicon_rotmat_synced[:, :, first_valid_idx]
            vicon_rpy_synced[:, i] = vicon_rpy_synced[:, first_valid_idx]
        
        for i in range(last_valid_idx + 1, len(imu_ts[0])):
            vicon_rotmat_synced[:, :, i] = vicon_rotmat_synced[:, :, last_valid_idx]
            vicon_rpy_synced[:, i] = vicon_rpy_synced[:, last_valid_idx]
    
    return vicon_rpy_synced, vicon_rotmat_synced


def simple_timestamp_alignment(imu_ts, vicon_ts, vicon_data):
    """Simple alignment by finding closest timestamps (alternative to Slerp)."""
    aligned_indices = []
    
    for imu_time in imu_ts[0]:
        time_diffs = np.abs(vicon_ts[0] - imu_time)
        closest_idx = np.argmin(time_diffs)
        aligned_indices.append(closest_idx)
    
    if len(vicon_data.shape) == 2:  # 2D array case
        aligned_data = vicon_data[:, aligned_indices]
    else:  # 3D array case (rotation matrices)
        aligned_data = vicon_data[:, :, aligned_indices]
    
    return aligned_data


def mat_to_angle(rotation_matrices):
    """Convert rotation matrices (ZYX Euler) to roll, pitch, yaw angles."""
    _, _, N = rotation_matrices.shape
    orientations = np.zeros((3, N))
    
    for i in range(N):
        R = rotation_matrices[:, :, i]
        
        # Extract rotation matrix elements
        r11, r12, r13 = R[0, :]
        r21, r22, r23 = R[1, :]
        r31, r32, r33 = R[2, :]
        
        # Convert to Euler angles (ZYX order)
        roll = np.arctan2(r32, r33)
        pitch = np.arctan2(-r31, np.sqrt(r11**2 + r21**2))
        yaw = np.arctan2(r21, r11)
        
        orientations[:, i] = [roll, pitch, yaw]
    
    return orientations


def load_imu_data(imu_filename, vicon_filename, mode="train", use_slerp=True):
    """Load IMU and Vicon data from .mat files with optional Slerp synchronization."""
    # Construct file paths based on mode
    absolute_path = os.path.dirname(__file__)
    
    if mode == "train":
        imu_data_path = os.path.join(absolute_path, f'../Data/Train/IMU/{imu_filename}.mat')
        vicon_data_path = os.path.join(absolute_path, f'../Data/Train/Vicon/{vicon_filename}.mat')
    else:  # test mode
        imu_data_path = os.path.join(absolute_path, f'../Data/Test/IMU/{imu_filename}.mat')
        vicon_data_path = os.path.join(absolute_path, f'../Data/Train/Vicon/{vicon_filename}.mat')
    
    imu_params_path = os.path.join(absolute_path, '../IMUParams.mat')
    
    # Load data
    imu_data = io.loadmat(imu_data_path)
    imu_params = io.loadmat(imu_params_path)['IMUParams']
    vicon_data = io.loadmat(vicon_data_path)
    
    # Extract IMU data
    imu_vals = imu_data['vals']  # Raw IMU values
    imu_ts = imu_data['ts']      # IMU timestamps
    
    # Extract Vicon data (original, unsynchronized)
    vicon_rotmat_orig = vicon_data['rots']  # Rotation matrices
    vicon_ts_orig = vicon_data['ts']        # Vicon timestamps
    
    # Convert IMU data to physical units
    # Gyroscope bias (average of first 200 samples)
    bg = np.array([
        np.average(imu_vals[3, 0:200]),  # omega_z bias
        np.average(imu_vals[4, 0:200]),  # omega_x bias  
        np.average(imu_vals[5, 0:200])   # omega_y bias
    ])
    
    # Convert accelerometer and gyroscope values
    gyro_scale_factor = (3300/1023) * (np.pi/180) * 0.3
    
    if mode == "train":
        imu_vals_converted = np.array([
            (imu_vals[0, :] * imu_params[0, 0] + imu_params[1, 0]) * 9.81,  # ax
            (imu_vals[1, :] * imu_params[0, 1] + imu_params[1, 1]) * 9.81,  # ay
            (imu_vals[2, :] * imu_params[0, 2] + imu_params[1, 2]) * 9.81,  # az
            gyro_scale_factor * (imu_vals[3, :] - bg[0]),                   # omega_z -> omega_x
            gyro_scale_factor * (imu_vals[4, :] - bg[1]),                   # omega_x -> omega_y
            gyro_scale_factor * (imu_vals[5, :] - bg[2])                    # omega_y -> omega_z
        ])
    else:  # test mode - no gravity scaling for accelerometer
        imu_vals_converted = np.array([
            (imu_vals[0, :] * imu_params[0, 0] + imu_params[1, 0]),     # ax
            (imu_vals[1, :] * imu_params[0, 1] + imu_params[1, 1]),     # ay  
            (imu_vals[2, :] * imu_params[0, 2] + imu_params[1, 2]),     # az
            gyro_scale_factor * (imu_vals[3, :] - bg[0]),               # omega_z -> omega_x
            gyro_scale_factor * (imu_vals[4, :] - bg[1]),               # omega_x -> omega_y
            gyro_scale_factor * (imu_vals[5, :] - bg[2])                # omega_y -> omega_z
        ])
    
    # Synchronize Vicon data with IMU timestamps
    if use_slerp:
        print("Using Slerp interpolation for data synchronization...")
        vicon_rpy, vicon_rotmat = synchronize_data_with_slerp(imu_ts, vicon_ts_orig, vicon_rotmat_orig)
        vicon_ts = imu_ts  # Synchronized timestamps are now IMU timestamps
    else:
        print("Using simple timestamp alignment...")
        vicon_rotmat = simple_timestamp_alignment(imu_ts, vicon_ts_orig, vicon_rotmat_orig)
        vicon_rpy = mat_to_angle(vicon_rotmat)
        vicon_ts = imu_ts  # Aligned timestamps are now IMU timestamps
    
    return imu_vals_converted, imu_ts, vicon_rpy, vicon_ts, vicon_rotmat


def initialize_orientation(accel_data, gyro_data, world_gravity='Z-up'):
    """Initialize orientation and gyro bias from IMU rest data."""
    # Average the samples
    accel_mean = np.mean(accel_data, axis=1)
    gyro_mean = np.mean(gyro_data, axis=1)
    
    # Normalize gravity direction in body frame
    gravity_body = normalize_vector(accel_mean)
    
    # Define gravity direction in world frame
    if world_gravity == 'Z-up':
        gravity_world = np.array([0, 0, -1])
    elif world_gravity == 'Z-down':
        gravity_world = np.array([0, 0, 1])
    else:
        raise ValueError("world_gravity must be 'Z-up' or 'Z-down'")
    
    # Calculate rotation to align gravity vectors
    cross_product = np.cross(gravity_body, gravity_world)
    sine_angle = np.linalg.norm(cross_product)
    cosine_angle = np.dot(gravity_body, gravity_world)
    
    if sine_angle < 1e-8:  # Vectors are aligned or opposite
        if cosine_angle > 0:
            rotation_matrix = np.eye(3)
        else:  # 180 degree rotation
            axis = np.array([1, 0, 0]) if abs(gravity_body[0]) < 0.9 else np.array([0, 1, 0])
            rotation_axis = normalize_vector(np.cross(gravity_body, axis))
            rotation_matrix = R.from_rotvec(np.pi * rotation_axis).as_matrix()
    else:
        # Rodrigues' rotation formula
        unit_axis = cross_product / sine_angle
        skew_matrix = skew_symmetric_matrix(unit_axis)
        rotation_matrix = (np.eye(3) + np.sin(np.arccos(cosine_angle)) * skew_matrix + 
                          (1 - cosine_angle) * np.dot(skew_matrix, skew_matrix))
    
    # Convert to quaternion and Euler angles
    quaternion = R.from_matrix(rotation_matrix).as_quat()  # [x, y, z, w]
    
    roll = np.arctan2(gravity_body[1], gravity_body[2])
    pitch = np.arctan2(-gravity_body[0], np.sqrt(gravity_body[1]**2 + gravity_body[2]**2))
    yaw = 0.0
    
    return quaternion, (roll, pitch, yaw)


# =============================================================================
# ATTITUDE ESTIMATION ALGORITHMS
# =============================================================================

def only_gyro(omega, initial_orientation, timestamps):
    """Estimate orientation using only gyroscope data via numerical integration."""
    _, N = omega.shape
    orientations = np.zeros((3, N))
    orientations[:, 0] = initial_orientation
    
    for i in range(N-1):
        # Current orientation angles
        phi = orientations[0, i]    # roll
        theta = orientations[1, i]  # pitch
        psi = orientations[2, i]    # yaw
        
        # Conversion matrix from body angular velocities to Euler angle rates
        T = np.array([
            [1, np.sin(phi)*np.tan(theta), np.cos(phi)*np.tan(theta)],
            [0, np.cos(phi), -np.sin(phi)],
            [0, np.sin(phi)/np.cos(theta), np.cos(phi)/np.cos(theta)]
        ])
        
        # Numerical integration: orientation(t+1) = orientation(t) + orientation_dot * dt
        dt = timestamps[0, i+1] - timestamps[0, i]
        orientation_dot = np.dot(T, omega[:, i])
        orientations[:, i+1] = orientations[:, i] + orientation_dot * dt
    
    return orientations


def only_acc(accelerations):
    """Estimate orientation using only accelerometer data."""
    _, N = accelerations.shape
    orientations = np.zeros((3, N))
    
    for i in range(N):
        ax = accelerations[0, i]
        ay = accelerations[1, i] 
        az = accelerations[2, i]
        
        # Calculate roll and pitch from gravity vector
        roll = np.arctan2(ay, np.sqrt(ax**2 + az**2))
        pitch = np.arctan2(-ax, np.sqrt(ay**2 + az**2))
        yaw = 0  # Cannot be determined from accelerometer alone
        
        orientations[:, i] = [roll, pitch, yaw]
    
    return orientations


def complementary_filter(accelerations, omega, vicon_rpy, timestamps, alpha=0.98):
    """Fuse gyroscope and accelerometer data using complementary filter."""
    _, N = accelerations.shape
    
    # Initialize with average of first 200 Vicon measurements
    initial_orientation = np.array([
        np.average(vicon_rpy[0, 0:200]),
        np.average(vicon_rpy[1, 0:200]), 
        np.average(vicon_rpy[2, 0:200])
    ])
    
    # Get orientations from each sensor
    gyro_orientations = only_gyro(omega, initial_orientation, timestamps)
    acc_orientations = only_acc(accelerations)
    
    # Apply complementary filter
    orientations = np.zeros((3, N))
    orientations[:, 0] = initial_orientation
    
    for i in range(1, N):
        # Complementary filter: 
        # High-pass filter on gyro (removes drift)
        # Low-pass filter on accelerometer (removes noise)
        orientations[0, i] = alpha * gyro_orientations[0, i] + (1 - alpha) * acc_orientations[0, i]  # roll
        orientations[1, i] = alpha * gyro_orientations[1, i] + (1 - alpha) * acc_orientations[1, i]  # pitch
        orientations[2, i] = gyro_orientations[2, i]  # yaw (only from gyro, acc can't measure yaw)
    
    return orientations


def quaternion_multiply(q1, q2):
    """Multiply two quaternions in [w, x, y, z] format."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])


def madgwick_filter(accel, gyro, vicon_orientation, timestamps, beta=0.2):
    """Computes orientation estimates using Madgwick filter in ZXY Euler convention."""
    n_samples = accel.shape[1]
    dt = np.diff(timestamps.squeeze())
    
    # Initialize quaternion from ground truth average
    q = np.roll(R.from_euler('xyz', np.mean(vicon_orientation[:, :200], axis=1)).as_quat(), 1)
    q_hist = np.zeros((4, n_samples))
    q_hist[:, 0] = q
    
    for i in range(n_samples - 1):
        # Normalize accelerometer
        a_n = accel[:, i + 1] / np.linalg.norm(accel[:, i + 1])
        w, x, y, z = q
        
        # Objective function and Jacobian
        f = np.array([2*(x*z - w*y) - a_n[0], 2*(w*x + y*z) - a_n[1], 2*(0.5 - x**2 - y**2) - a_n[2]])
        J = np.array([[-2*y, 2*z, -2*w, 2*x], [2*x, 2*w, 2*z, 2*y], [0, -4*x, -4*y, 0]])
        
        # Gradient descent correction
        grad = J.T @ f
        grad_norm = np.linalg.norm(grad)
        corr = -(beta / grad_norm) * grad if grad_norm > 1e-6 else np.zeros(4)
        
        # Integrate quaternion
        q_dot = 0.5 * quaternion_multiply(q, np.array([0, *gyro[:, i + 1]])) + corr
        q = (q + q_dot * dt[i])
        q /= np.linalg.norm(q)
        q_hist[:, i + 1] = q
    
    # Convert to Euler angles
    return np.array([R.from_quat(np.roll(q_hist[:, i], -1)).as_euler('xyz', degrees=False) 
                     for i in range(n_samples)]).T


# =============================================================================
# UKF IMPLEMENTATION
# =============================================================================

def quaternion_to_euler(q):
    """Convert quaternion [w, x, y, z] → Euler angles (roll, pitch, yaw)."""
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_euler('xyz', degrees=False)


def rotation_matrix_to_quaternion(R_matrix):
    """Convert rotation matrix → quaternion [w, x, y, z]."""
    q = R.from_matrix(R_matrix).as_quat()  # [x, y, z, w]
    return np.array([q[3], q[0], q[1], q[2]])


def rotation_vector_to_quaternion(rv):
    """Rotation vector → quaternion [w, x, y, z]."""
    q = R.from_rotvec(rv).as_quat()  # [x, y, z, w]
    return np.array([q[3], q[0], q[1], q[2]])


def quaternion_to_rotation_vector(q):
    """Quaternion [w, x, y, z] → rotation vector."""
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_rotvec()


def calculate_quaternion_delta(w, dt):
    """Quaternion delta from angular velocity w (rad/s)."""
    return rotation_vector_to_quaternion(w * dt)


def quaternion_conjugate(q):
    """Compute the conjugate of a quaternion."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quaternion_inverse(q):
    """Compute the inverse of a quaternion."""
    return quaternion_conjugate(q) / (np.linalg.norm(q) ** 2)


def compute_sigma_points(P, Q, current_state):
    """Generate sigma points for UKF."""
    n = P.shape[0]  # dimension of error state (6)
    try:
        S = np.linalg.cholesky(P + Q)
    except np.linalg.LinAlgError:
        eigenvals, eigenvecs = np.linalg.eigh(P + Q)
        eigenvals = np.maximum(eigenvals, 1e-12)
        S = eigenvecs @ np.diag(np.sqrt(eigenvals))
    
    W = np.concatenate([np.sqrt(n) * S, -np.sqrt(n) * S], axis=1)
    
    X = np.zeros((7, 2 * n))  # 7 = 4 (quat) + 3 (omega)
    for i in range(2 * n):
        # Apply perturbation to quaternion part
        delta_q = rotation_vector_to_quaternion(W[:3, i])
        X[:4, i] = quaternion_multiply(current_state[:4], delta_q)
        X[:4, i] = X[:4, i] / np.linalg.norm(X[:4, i])  # Normalize
        
        # Apply perturbation to angular velocity part
        X[4:, i] = current_state[4:] + W[3:, i]
    
    return X, W


def iterative_global_diffeomorphism(Y):
    """Iterative Global Diffeomorphism for quaternion averaging."""
    qbar = Y[:4, 0].copy()
    qbar = qbar / np.linalg.norm(qbar)  # Ensure normalized
    num_pts = Y.shape[1]
    err_vectors = np.zeros((num_pts, 3))
    iter_ = 1
    mean_err = np.array([np.inf, np.inf, np.inf])
    thresh = 1e-6
    max_iter = 100
    
    while np.linalg.norm(mean_err) > thresh and iter_ <= max_iter:
        for i in range(num_pts):
            qi = Y[:4, i] / np.linalg.norm(Y[:4, i])  # Ensure normalized
            err_quat = quaternion_multiply(qi, quaternion_inverse(qbar))
            err_vectors[i, :] = quaternion_to_rotation_vector(err_quat)
        
        mean_err = np.mean(err_vectors, axis=0)
        mean_err_quat = rotation_vector_to_quaternion(mean_err)
        qbar = quaternion_multiply(mean_err_quat, qbar)
        qbar = qbar / np.linalg.norm(qbar)
        iter_ += 1
    
    omega_bar = np.mean(Y[4:, :], axis=1)
    return qbar, omega_bar


def compute_w_dash(Y, qbar, omega_bar):
    """Compute the W' for UKF."""
    num_pts = Y.shape[1]
    W_dash_RV = np.zeros((3, num_pts))
    W_dash_omega = np.zeros((3, num_pts))
    
    for i in range(num_pts):
        qi_norm = Y[:4, i] / np.linalg.norm(Y[:4, i])
        quat = quaternion_multiply(qi_norm, quaternion_inverse(qbar))
        W_dash_RV[:, i] = quaternion_to_rotation_vector(quat)
        W_dash_omega[:, i] = Y[4:, i] - omega_bar
    
    W_dash = np.concatenate([W_dash_RV, W_dash_omega], axis=0)
    return W_dash


def compute_apriori_covariance(W_dash):
    """Compute apriori covariance for UKF."""
    num_pts = W_dash.shape[1]
    Pk_bar = np.zeros((6, 6))
    for i in range(num_pts):
        W_dash_i = W_dash[:, i].reshape((6, 1))
        Pk_bar += np.matmul(W_dash_i, W_dash_i.T)
    Pk_bar /= num_pts
    return Pk_bar


def compute_measurement_z(Y):
    """Compute the measurement function for UKF."""
    num_pts = Y.shape[1]
    # Gravity vector in body frame (assuming accelerometer measures -gravity when stationary)
    g_world = np.array([0, 0, 0, -1], dtype=np.float64)  # -1g in z-direction
    Z = np.zeros((6, num_pts))
    
    for i in range(num_pts):
        q_norm = Y[:4, i] / np.linalg.norm(Y[:4, i])
        # Rotate gravity from world to body frame
        g_body_quat = quaternion_multiply(quaternion_multiply(quaternion_inverse(q_norm), g_world), q_norm)
        Z[:3, i] = g_body_quat[1:]  # Take vector part
        Z[3:, i] = Y[4:, i]  # Angular velocity measurement
    
    return Z


def compute_measurement_mean(Z):
    """Compute mean of measurement Z."""
    return np.mean(Z, axis=1)


def compute_measurement_mean_centered(Z):
    """Compute mean-centered measurement Z."""
    Z_mean = compute_measurement_mean(Z)
    Z_centered = Z - Z_mean[:, np.newaxis]
    return Z_centered


def compute_measurement_covariance(Z):
    """Compute measurement covariance Pzz."""
    Z_centered = compute_measurement_mean_centered(Z)
    Pzz = compute_apriori_covariance(Z_centered)
    return Pzz


def compute_innovation(acc, gyro, Z):
    """Compute the innovation term vk."""
    Zk = np.concatenate((acc, gyro), axis=0)
    vk = Zk - compute_measurement_mean(Z)
    return vk


def compute_cross_correlation_matrix(W_dash, Z_mean_centered):
    """Compute cross correlation matrix Pxz."""
    num_pts = W_dash.shape[1]
    Pxz = np.zeros((6, 6))
    for i in range(num_pts):
        W_dash_i = W_dash[:, i].reshape((6, 1))
        Z_mean_centered_i = Z_mean_centered[:, i].reshape((6, 1))
        Pxz += np.matmul(W_dash_i, Z_mean_centered_i.T)
    Pxz /= num_pts
    return Pxz


def ukf_predict(X, current_state, dt, W):
    """UKF prediction step."""
    Y = np.zeros_like(X)
    
    for i in range(X.shape[1]):
        # Propagate quaternion
        q_delta = calculate_quaternion_delta(X[4:, i], dt)
        Y[:4, i] = quaternion_multiply(X[:4, i], q_delta)
        Y[:4, i] = Y[:4, i] / np.linalg.norm(Y[:4, i])
        
        # Angular velocity remains the same (simple model)
        Y[4:, i] = X[4:, i]
    
    qbar, omega_bar = iterative_global_diffeomorphism(Y)
    xkbar = np.concatenate((qbar, omega_bar), axis=0)
    W_dash = compute_w_dash(Y, qbar, omega_bar)
    Pk_bar = compute_apriori_covariance(W_dash)
    
    Z = compute_measurement_z(Y)
    z_mean_centered = compute_measurement_mean_centered(Z)
    Pzz = compute_measurement_covariance(Z)
    
    return Y, Z, xkbar, Pk_bar, W_dash, z_mean_centered, Pzz


def ukf_state_update(acc, gyro, Z, xkbar, Pk_bar, W_dash, z_mean_centered, Pzz, R_matrix):
    """UKF state update step."""
    Vk = compute_innovation(acc, gyro, Z)
    Pvv = Pzz + R_matrix
    Pxz = compute_cross_correlation_matrix(W_dash, z_mean_centered)
    
    # Regularize Pvv to ensure invertibility
    Pvv += 1e-8 * np.eye(6)
    
    try:
        Kk = np.matmul(Pxz, np.linalg.inv(Pvv))
    except np.linalg.LinAlgError:
        Kk = np.matmul(Pxz, np.linalg.pinv(Pvv))
    
    Kkvk = np.matmul(Kk, Vk)
    
    # Update quaternion
    delta_q = rotation_vector_to_quaternion(Kkvk[:3])
    quat = quaternion_multiply(xkbar[:4], delta_q)
    quat = quat / np.linalg.norm(quat)
    
    # Update angular velocity bias
    omega_updated = xkbar[4:] + Kkvk[3:]
    
    xkbarhat = np.concatenate((quat, omega_updated), axis=0)
    Pk = Pk_bar - np.matmul(Kk, np.matmul(Pvv, Kk.T))
    
    # Ensure Pk remains positive semidefinite
    eigenvals, eigenvecs = np.linalg.eigh(Pk)
    eigenvals = np.maximum(eigenvals, 1e-12)
    Pk = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
    
    return Pk, xkbarhat


def unscented_kalman_filter(accelerations, angular_velocities, vicon_data, timestamps):
    """Main UKF function."""
    N = accelerations.shape[1]
    
    # Handle different timestamp formats
    if len(timestamps.shape) > 1:
        timestamps_flat = timestamps.flatten()  # Convert [1, N] to [N,]
    else:
        timestamps_flat = timestamps  # Already [N,]
    
    # Initialize with first vicon measurement or identity
    if vicon_data is not None:
        initial_q = rotation_matrix_to_quaternion(vicon_data[:, :, 0])
    else:
        initial_q = np.array([1.0, 0.0, 0.0, 0.0])  # Identity quaternion
    
    # Initialize state: [qw, qx, qy, qz, omega_x, omega_y, omega_z]
    current_state = np.concatenate([initial_q, angular_velocities[:, 0]])
    
    # Store results
    q_ukf = [initial_q.copy()]
    roll_ukf = []
    pitch_ukf = []
    yaw_ukf = []
    
    P = np.eye(6) * np.array([2e-2, 2e-2, 2e-2, 2e-3, 2e-3, 2e-3])
    Q = np.diag([1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6])  # small process noise for biases
    R_matrix = np.diag([0.68, 0.68, 0.68, 0.057, 0.057, 0.057])    # your original R as starting point
    
    # Main UKF loop
    for k in range(1, N):
        # Time step
        dt = timestamps_flat[k] - timestamps_flat[k-1]
        
        if dt <= 0:
            dt = 0.01  # Default time step
        
        # Generate sigma points
        X, W = compute_sigma_points(P, Q, current_state)
        
        # Prediction step
        Y, Z, xkbar, Pk_bar, W_dash, z_mean_centered, Pzz = ukf_predict(X, current_state, dt, W)
        
        # Update step
        acc = accelerations[:, k]
        gyro = angular_velocities[:, k]
        P, current_state = ukf_state_update(acc, gyro, Z, xkbar, Pk_bar, W_dash, 
                                          z_mean_centered, Pzz, R_matrix)
        current_state[:4] = current_state[:4] / np.linalg.norm(current_state[:4])

        # Store results
        q_ukf.append(current_state[:4].copy())
        
        # Convert to Euler angles
        roll, pitch, yaw = quaternion_to_euler(current_state[:4])
        roll_ukf.append(roll)
        pitch_ukf.append(pitch)  
        yaw_ukf.append(yaw)
    
    # Convert first quaternion to Euler as well
    roll, pitch, yaw = quaternion_to_euler(q_ukf[0])
    roll_ukf.insert(0, roll)
    pitch_ukf.insert(0, pitch)
    yaw_ukf.insert(0, yaw)
    
    return np.array(q_ukf), np.array(roll_ukf), np.array(pitch_ukf), np.array(yaw_ukf), timestamps_flat


# =============================================================================
# PLOTTING AND VISUALIZATION
# =============================================================================

def plot_results(imu_ts, vicon_ts, gyro_orient, acc_orient, comp_orient, madg_orient, ukf_orient, vicon_rpy, dataset="Dataset_1", mode="train"):
    """Plot the orientation results from all methods."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # Roll plot
    if mode == "train":
        axes[0].plot(vicon_ts[0], vicon_rpy[0, :], color="black", linestyle="-", linewidth=1.2, label="Vicon (Ground Truth)")
    
    axes[0].plot(imu_ts[0], gyro_orient[0, :], color="tomato", linestyle="-", linewidth=1.2, label="Gyroscope Only")
    axes[0].plot(imu_ts[0], acc_orient[0, :], color="mediumseagreen", linestyle="-", linewidth=1.2, label="Accelerometer Only")
    axes[0].plot(imu_ts[0], comp_orient[0, :], color="royalblue", linestyle="-", linewidth=1.2, label="Complementary Filter")
    axes[0].plot(imu_ts[0], madg_orient[0, :], color="gold", linestyle="-", linewidth=1.2, label="Madgwick Filter")
    axes[0].plot(imu_ts[0], ukf_orient[0, :], color="lightblue", linestyle="-", linewidth=1.2, label="UKF Filter")
    axes[0].set_title('Roll Angle (X-axis rotation)')
    axes[0].set_ylabel('Angle (radians)')
    axes[0].legend(loc='upper left', bbox_to_anchor=(1.05, 1), borderaxespad=0., fontsize='small')
    axes[0].grid(True)
    
    # Pitch plot
    if mode == "train":
        axes[1].plot(vicon_ts[0], vicon_rpy[1, :], color="black", linestyle="-", linewidth=1.2, label="Vicon (Ground Truth)")
    
    axes[1].plot(imu_ts[0], gyro_orient[1, :], color="tomato", linestyle="-", linewidth=1.2, label="Gyroscope Only")
    axes[1].plot(imu_ts[0], acc_orient[1, :], color="mediumseagreen", linestyle="-", linewidth=1.2, label="Accelerometer Only")
    axes[1].plot(imu_ts[0], comp_orient[1, :], color="royalblue", linestyle="-", linewidth=1.2, label="Complementary Filter")
    axes[1].plot(imu_ts[0], madg_orient[1, :], color="gold", linestyle="-", linewidth=1.2, label="Madgwick Filter")
    axes[1].plot(imu_ts[0], ukf_orient[1, :], color="lightblue", linestyle="-", linewidth=1.2, label="UKF Filter")
    axes[1].set_title('Pitch Angle (Y-axis rotation)')
    axes[1].set_ylabel('Angle (radians)')
    axes[1].legend(loc='upper left', bbox_to_anchor=(1.05, 1), borderaxespad=0., fontsize='small')
    axes[1].grid(True)
    
    # Yaw plot
    if mode == "train":
        axes[2].plot(vicon_ts[0], vicon_rpy[2, :], color="black", linestyle="-", linewidth=1.2, label="Vicon (Ground Truth)")
    
    axes[2].plot(imu_ts[0], gyro_orient[2, :], color="tomato", linestyle="-", linewidth=1.2, label="Gyroscope Only")
    axes[2].plot(imu_ts[0], acc_orient[2, :], color="mediumseagreen", linestyle="-", linewidth=1.2, label="Accelerometer Only")
    axes[2].plot(imu_ts[0], comp_orient[2, :], color="royalblue", linestyle="-", linewidth=1.2, label="Complementary Filter")
    axes[2].plot(imu_ts[0], madg_orient[2, :], color="gold", linestyle="-", linewidth=1.2, label="Madgwick Filter")
    axes[2].plot(imu_ts[0], ukf_orient[2, :], color="lightblue", linestyle="-", linewidth=1.2, label="UKF Filter")
    axes[2].set_title('Yaw Angle (Z-axis rotation)')
    axes[2].set_xlabel('Time (seconds)')
    axes[2].set_ylabel('Angle (radians)')
    axes[2].legend(loc='upper left', bbox_to_anchor=(1.05, 1), borderaxespad=0., fontsize='small')
    axes[2].grid(True)
    
    plt.savefig(f"plots/{dataset}_{mode}_orientation_results.png", dpi=600, bbox_inches='tight')
    print(f"Plot saved as {dataset}_{mode}_orientation_results.png")
    plt.tight_layout()
    # plt.show()


def angle_to_matrix(angles):
    """Convert Euler angles to rotation matrices (ZYX)."""
    _, N = angles.shape
    matrices = np.zeros((3, 3, N))
    for i in range(N):
        roll = angles[0, i]
        pitch = angles[1, i]
        yaw = angles[2, i]
        mat1 = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        mat2 = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
        mat3 = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
        matrices[:, :, i] = np.dot(np.dot(mat1, mat2), mat3)
    return matrices


def animate_frame(i, acc_orientations, gyro_orientations, comp_orientations, madg_orientations, ukf_orientations, vicon_mats ):
    """Create single frame of animation."""
    # Clear the figure
    plt.clf()
    
    # Convert orientations to rotation matrices
    acc_mats = angle_to_matrix(acc_orientations)
    gyro_mats = angle_to_matrix(gyro_orientations)
    comp_mats = angle_to_matrix(comp_orientations)
    madg_mats = angle_to_matrix(madg_orientations)
    ukf_mats = angle_to_matrix(ukf_orientations)
    n_plots = 6

    
    # Create subplots
    if n_plots == 6:
        ax1 = plt.subplot(161, projection='3d')
        ax2 = plt.subplot(162, projection='3d')
        ax3 = plt.subplot(163, projection='3d')
        ax4 = plt.subplot(164, projection='3d')
        ax5 = plt.subplot(165, projection='3d')
        ax6 = plt.subplot(166, projection='3d')
        
        ax1.set_title(f'Gyro (frame {i})')
        ax2.set_title(f'Accel (frame {i})')
        ax3.set_title(f'Comp Filter (frame {i})')
        ax4.set_title(f'Madgwick (frame {i})')
        ax5.set_title(f'UKF (frame {i})')
        ax6.set_title(f'Vicon (frame {i})')
        
        # Plot rotations (every 10th frame)
        frame_idx = min(10 * i, acc_orientations.shape[1] - 1)
        rotplot(gyro_mats[:, :, frame_idx], ax1)
        rotplot(acc_mats[:, :, frame_idx], ax2)
        rotplot(comp_mats[:, :, frame_idx], ax3)
        rotplot(madg_mats[:, :, frame_idx], ax4)
        rotplot(ukf_mats[:, :, frame_idx], ax5)
        rotplot(vicon_mats[:, :, frame_idx], ax6)



def create_animation(acc_orientations, gyro_orientations, comp_orientations, madg_orientations, ukf_orientations,
                    vicon_rotmat, output_filename, dataset_idx, mode="train", fps=30):
    """Create animation video of orientation estimation results."""
    try:
        # Create outputs directory
        output_dir = "outputs"
        os.makedirs(output_dir, exist_ok=True)
        
        # Determine number of frames (every 10th sample)
        _, N = acc_orientations.shape
        n_frames = min(200, N // 10)  # Limit to 200 frames, using every 10th sample
        
        if n_frames <= 0:
            print("Not enough data points for animation")
            return
            
        print(f"Creating animation with {n_frames} frames...")
        
        # Set up the figure

        fig = plt.figure(figsize=(24, 4))

        
        # Create animation
        ani = animation.FuncAnimation(
            fig, animate_frame, frames=n_frames,
            fargs=(acc_orientations, gyro_orientations, comp_orientations, 
                  madg_orientations, ukf_orientations, vicon_rotmat),
            repeat=False, interval=100, blit=False
        )
        
        # Save animation
        full_output_path = os.path.join(output_dir, f'{output_filename}_dataset_{dataset_idx}_{mode}.gif')
        
        # Use Pillow writer for GIF (more reliable)
        try:
            writer = animation.PillowWriter(fps=fps)
            ani.save(full_output_path, writer=writer)
            print(f"Animation saved as {full_output_path}")
        except Exception as e:
            print(f"Animation save failed: {e}")
        
        plt.close(fig)
        
    except Exception as e:
        print(f"Error creating animation: {e}")
        import traceback
        traceback.print_exc()


# =============================================================================
# MAIN PROCESSING FUNCTIONS
# =============================================================================

def run_train_mode(create_video=False):
    """Run the training mode functionality."""
    print("=== TRAINING MODE ===")
    
    # Base paths
    imu_base = "../Data/Train/IMU/"
    vicon_base = "../Data/Train/Vicon/"
    
    # Get all IMU files
    imu_files = sorted(glob.glob(os.path.join(imu_base, "imuRaw*.mat")))
    
    for imu_file in imu_files:
        # Extract the index number
        idx = os.path.splitext(os.path.basename(imu_file))[0].replace("imuRaw", "")
        vicon_file = os.path.join(vicon_base, f"viconRot{idx}.mat")
        
        if not os.path.exists(vicon_file):
            print(f"Vicon file missing for index {idx}, skipping...")
            continue
        
        print(f"\nProcessing Dataset {idx}...")
        print("Loading IMU and Vicon data...")
        
        # Load data with Slerp synchronization
        imu_vals, imu_ts, vicon_rpy, vicon_ts, vicon_rotmat = load_imu_data(
            f"imuRaw{idx}", f"viconRot{idx}", mode="train", use_slerp=True
        )
        
        # Separate acceleration and angular velocity data
        accelerations = imu_vals[0:3, :]  # [ax, ay, az]
        omega_zxy = imu_vals[3:6, :]      # [omega_z, omega_x, omega_y] from IMU
        omega_xyz = np.array([omega_zxy[1, :], omega_zxy[2, :], omega_zxy[0, :]])  # Reorder to [omega_x, omega_y, omega_z]
        
        print(f"Data loaded: {imu_vals.shape[1]} IMU samples, {vicon_rpy.shape[1]} Vicon samples")
        
        # Initial orientation from Vicon (average of first 200 samples)
        initial_orientation = np.array([
            np.average(vicon_rpy[0, 0:200]),
            np.average(vicon_rpy[1, 0:200]),
            np.average(vicon_rpy[2, 0:200])
        ])
        
        print(f"Initial orientation (rad): Roll={initial_orientation[0]:.3f}, Pitch={initial_orientation[1]:.3f}, Yaw={initial_orientation[2]:.3f}")
        
        # Method 1: Gyroscope-only estimation
        print("\n1. Computing orientation using gyroscope only...")
        gyro_orientations = only_gyro(omega_xyz, initial_orientation, imu_ts)
        
        # Method 2: Accelerometer-only estimation  
        print("2. Computing orientation using accelerometer only...")
        acc_orientations = only_acc(accelerations)

        # Method 3: Complementary filter
        print("3. Computing orientation using complementary filter...")
        alpha = 0.98  # Filter coefficient
        comp_orientations = complementary_filter(accelerations, omega_xyz, vicon_rpy, imu_ts, alpha)
        
        print(f"Complementary filter alpha value: {alpha}")
        
        # Method 4: Madgwick filter
        print("4. Computing orientation using Madgwick filter...")
        beta = 0.12  # Filter coefficient
        madg_orientations = madgwick_filter(accelerations, omega_xyz, vicon_rpy, imu_ts, beta)
        
        # Method 5: UKF filter
        print("5. Computing orientation using UKF filter...")
        q_ukf, roll_ukf, pitch_ukf, yaw_ukf, timestamps = unscented_kalman_filter(accelerations, omega_xyz, vicon_rotmat, imu_ts)
        ukf_orientation = np.array([roll_ukf, pitch_ukf, yaw_ukf])

        # Plot results
        print("\nPlotting results...") 
        plot_results(imu_ts, vicon_ts, gyro_orientations, acc_orientations, comp_orientations, 
                    madg_orientations, ukf_orientation, vicon_rpy, dataset=f"Dataset_{idx}", mode="train")
        
        # Create animation if requested
        if create_video:
            print("\nCreating animation...")
            create_animation(acc_orientations, gyro_orientations, comp_orientations, 
                           madg_orientations, ukf_orientation, vicon_rotmat, "train_animation", idx, mode="train")
        
        # Calculate and print error metrics
        print("\n=== RESULTS SUMMARY ===")
        
        gyro_rmse = calculate_rmse_errors(gyro_orientations, vicon_rpy)
        acc_rmse = calculate_rmse_errors(acc_orientations, vicon_rpy)
        comp_rmse = calculate_rmse_errors(comp_orientations, vicon_rpy)
        madg_rmse = calculate_rmse_errors(madg_orientations, vicon_rpy)
        ukf_rmse = calculate_rmse_errors(ukf_orientation, vicon_rpy)
        
        print(f"Gyroscope RMSE (rad):     Roll={gyro_rmse[0]:.4f}, Pitch={gyro_rmse[1]:.4f}, Yaw={gyro_rmse[2]:.4f}")
        print(f"Accelerometer RMSE (rad): Roll={acc_rmse[0]:.4f}, Pitch={acc_rmse[1]:.4f}, Yaw={acc_rmse[2]:.4f}")
        print(f"Complementary RMSE (rad): Roll={comp_rmse[0]:.4f}, Pitch={comp_rmse[1]:.4f}, Yaw={comp_rmse[2]:.4f}")
        print(f"Madgwick RMSE (rad):      Roll={madg_rmse[0]:.4f}, Pitch={madg_rmse[1]:.4f}, Yaw={madg_rmse[2]:.4f}")
        print(f"UKF RMSE (rad):           Roll={ukf_rmse[0]:.4f}, Pitch={ukf_rmse[1]:.4f}, Yaw={ukf_rmse[2]:.4f}")
        
        print(f"\nFusion factor α = {alpha}, β = {beta}")


def run_test_mode(create_video=False):
    """Run the testing mode functionality."""
    print("=== TESTING MODE ===")
    
    # Process all available IMU datasets
    imu_base_path = "../Data/Test/IMU/"
    imu_files = sorted(glob.glob(os.path.join(imu_base_path, "imuRaw*.mat")))
    
    for imu_file in imu_files:
        # Extract dataset index
        dataset_index = os.path.splitext(os.path.basename(imu_file))[0].replace("imuRaw", "")
        print(f"\n{'='*50}")
        print(f"Processing Dataset {dataset_index}")
        print('='*50)
        
        try:
            # Load and synchronize data
            print("Loading IMU and Vicon data...")
            imu_values, imu_timestamps, vicon_rpy, vicon_timestamps, vicon_rotmat = \
                load_imu_data(f"imuRaw{dataset_index}", "viconRot1", mode="test", use_slerp=False)
            
            # Separate sensor data
            accelerations = imu_values[0:3, :]  # [ax, ay, az]
            omega_zxy = imu_values[3:6, :]      # [omega_z, omega_x, omega_y] from IMU
            angular_velocities = np.array([omega_zxy[1, :], omega_zxy[2, :], omega_zxy[0, :]])  # [wx, wy, wz]
            
            print(f"Data loaded: {imu_values.shape[1]} IMU samples, {vicon_rpy.shape[1]} Vicon samples")
            
            # Initialize orientation from first 200 samples
            initial_quaternion, initial_rpy = initialize_orientation(
                accelerations[:, :200], angular_velocities[:, :200], world_gravity='Z-up'
            )
            
            print(f"Initial orientation (rad): Roll={initial_rpy[0]:.3f}, "
                  f"Pitch={initial_rpy[1]:.3f}, Yaw={initial_rpy[2]:.3f}")
            initial_rpy = np.array([0, 0, 0])
            
            # Method 1: Gyroscope-only estimation
            print("\n1. Computing orientation using gyroscope only...")
            gyro_orientations = only_gyro(angular_velocities, initial_rpy, imu_timestamps)
            
            # Method 2: Accelerometer-only estimation
            print("2. Computing orientation using accelerometer only...")
            accel_orientations = only_acc(accelerations)
            
            # Method 3: Complementary filter
            print("3. Computing orientation using complementary filter...")
            alpha = 0.98  # Filter coefficient
            comp_orientations = complementary_filter(
                accelerations, angular_velocities, vicon_rpy, imu_timestamps, alpha
            )
            print(f"   Complementary filter alpha value: {alpha}")
            
            # Method 4: Madgwick filter
            print("4. Computing orientation using Madgwick filter...")
            beta = 0.22  # Filter gain
            madg_orientations = madgwick_filter(
                accelerations, angular_velocities, comp_orientations, imu_timestamps, beta
            )
            print(f"   Madgwick filter beta value: {beta}")

            # Method 5: UKF filter
            print("5. Computing orientation using UKF filter...")
            q_ukf, roll_ukf, pitch_ukf, yaw_ukf, timestamps = unscented_kalman_filter(accelerations, angular_velocities, vicon_rotmat, imu_timestamps)
            ukf_orientation = np.array([roll_ukf, pitch_ukf, yaw_ukf])

            # Plot results
            print("\n6. Generating plots...")
            plot_results(
                imu_timestamps, vicon_timestamps, gyro_orientations, 
                accel_orientations, comp_orientations, madg_orientations, ukf_orientation,
                vicon_rpy, dataset=f"Dataset_{dataset_index}", mode="test"
            )
            
            # Create animation if requested
            if create_video:
                print("\n7. Creating animation...")
                create_animation(accel_orientations, gyro_orientations, comp_orientations, 
                               madg_orientations, ukf_orientation, vicon_rotmat, "test_animation", dataset_index, mode="test")
            
            # For test mode, we don't have ground truth to compare against
            print("\n=== TEST MODE RESULTS ===")
            print("Test mode completed - no ground truth comparison available")
            print("Results saved to plots for visual inspection")
            
        except Exception as e:
            print(f"Error processing dataset {dataset_index}: {str(e)}")
            continue
    
    print(f"\n{'='*50}")
    print("Processing completed for all test datasets.")
    print('='*50)


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(description='IMU Attitude Estimation System')
    parser.add_argument('mode', choices=['train', 'test'], 
                       help='Mode to run: train (with ground truth) or test (without ground truth)')
    parser.add_argument('--video', action='store_true',
                       help='Create animation videos of the orientation results')
    
    args = parser.parse_args()
    
    # Create output directories if they don't exist
    os.makedirs("plots", exist_ok=True)
    if args.video:
        os.makedirs("outputs", exist_ok=True)
        print("Animation mode enabled - videos will be created")
    
    if args.mode == 'train':
        run_train_mode(create_video=args.video)
    elif args.mode == 'test':
        run_test_mode(create_video=args.video)


if __name__ == "__main__":
    # Add path for helper functions if needed
    print(sys.path.append(os.path.join(os.path.dirname(__file__), '..')))
    main()