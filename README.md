# Multimodal-Stress-Detection-using-Centralized-and-Federated-Deep-Learning


## Overview

This project develops machine learning and deep learning models for stress detection using physiological signals from the WESAD dataset. Both a traditional centralized learning workflow and a privacy preserving federated learning simulation are implemented. The goal is to evaluate whether stress classification models can be trained effectively without directly sharing user data.

This project was created for the course DSP5100 Sustainable Artificial Intelligence in Healthcare.

---

## Objectives

1. Build reproducible preprocessing and feature engineering pipelines for WESAD  
2. Train baseline machine learning models using engineered features  
3. Train deep learning models directly on raw sensor signals  
4. Evaluate models using subject level cross validation  
5. Simulate federated learning training using multiple clients  
6. Compare performance between centralized and federated setups  

---

## Dataset

**WESAD: Wearable Stress and Affect Detection**

• 15 subjects  
• Wrist and chest physiological signals  
• Labels mapped to 3 classes: Relaxed, Stress, Amusement  

Signals used include:

Electrodermal activity  
Accelerometer  
Blood volume pulse  
Temperature  
Respiration  
Electromyography  
Electrocardiogram  

Windows were created from continuous data and mapped to subject identifiers to enable subject based evaluation splits.

---

## Preprocessing and Feature Engineering

Two parallel representations were created:

### 1. Engineered feature set for Machine Learning

Aggregated statistical features across windows  
Stored in CSV form for Random Forest training  

### 2. Raw signal tensors for Deep Learning

Wrist and chest channels combined  
Signals shaped as (channels, timesteps)  
Stored as NumPy arrays for CNN and CNN LSTM models  

Exploratory Data Analysis verified class balance, signal quality, and modality differences.

---

## Models Implemented

### Machine Learning

Random Forest Classifier  
Leave One Subject Out evaluation  

### Deep Learning

1D Convolutional Neural Network  
CNN LSTM hybrid network  

Cross entropy loss with class weighting was applied to handle imbalance.

---

## Evaluation Strategy

Leave One Subject Out cross validation was used so that each participant serves as a held out test subject once. This ensures realistic generalisation to unseen users.

Metrics include:

Accuracy  
Macro averaged F1 score  
ROC AUC  
Precision Recall AUC  
Confusion matrices  

All results and classification reports are saved to the `results` folder.

---

## Federated Learning Simulation

Federated learning was simulated using independent clients that each train on different subject subsets. After local updates, model weights are aggregated using FedAvg before the next round.

Key properties:

Clients never share raw data  
Training happens locally per client  
Aggregation happens centrally  
Multiple communication rounds  

Performance of federated models is compared to centralized training.

---

## Key Insights

• Deep learning models outperform classical machine learning when trained on raw multimodal signals  
• CNN LSTM performs well by capturing temporal dynamics  
• Federated learning achieves competitive performance compared to centralized training  
• Subject level variation is significant, supporting the need for robust validation  
• Class weighting improves fairness between classes  

---

## Technology and Tools

Python  
PyTorch  
Scikit Learn  
NumPy  
Pandas  
Matplotlib  
Jupyter  

Machine Learning  
Deep Learning  
Federated Learning  

---



