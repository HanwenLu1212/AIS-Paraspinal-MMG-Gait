# AIS-Paraspinal-MMG-Gait
Code for: Paraspinal Muscle Activity Assessment During Gait in Adolescent Idiopathic Scoliosis using Mechanomyography

## Overview
This repository contains the 1D convolutional neural network (1D CNN) classification pipeline used to distinguish patients with adolescent idiopathic scoliosis (AIS) from healthy controls, based on 12-channel paraspinal mechanomyography (MMG) signals recorded during gait.

Model performance was evaluated using five-fold nested cross-validation (outer 5-fold for performance estimation, inner 3-fold for hyperparameter selection). The classification threshold was determined by maximizing Youden's Index (sensitivity + specificity − 1).

## Repository Contents
- mmg_nested_cv_youden.py : Main pipeline: 1D CNN with nested cross-validation and Youden threshold selection
- requirements.txt: Python dependencies
- run_linux_mac.sh: Run script for Linux and macOS
- run_windows.bat: Run script for Windows
- data/: Data directory (not included, see Data Availability below)
- outputs/: Model outputs and results

## Model Architecture

Each input is a preprocessed 12-channel MMG signal truncated to 1,000 time points.

Network structure:
- Repeated blocks of Conv1d → Batch Normalization → ReLU → Dropout
- Adaptive average pooling
- 32-unit fully connected layer
- Sigmoid output unit

Hyperparameters selected via inner cross-validation:
- Number of convolutional layers: 2, 3, or 4
- Kernel size: 3 or 5
- Initial channel size: 16 or 32
- Dropout rate: 0.2 or 0.3

Training settings:
- Loss function: class-weighted binary cross-entropy
- Optimizer: AdamW (learning rate 5e-4, weight decay 1e-4)
- Batch size: 16
- Early stopping patience: 30 epochs
- Framework: PyTorch

## Data Availability

The datasets generated and analyzed during this study are not publicly available due to the fact that they contain sensitive personal information of the participants. However, they are available from the corresponding authors on reasonable request.

## License

This code is released for academic research purposes only.
