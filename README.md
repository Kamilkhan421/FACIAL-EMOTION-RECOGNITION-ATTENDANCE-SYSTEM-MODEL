# CNN Nationality Detection Model

A sophisticated Convolutional Neural Network (CNN) implementation for multi-task prediction including nationality, emotion, age, and dress color detection.

## 🚀 Features

- **Advanced CNN Architecture**: Multi-layer CNN with 1.2M parameters
- **Multi-task Learning**: Simultaneous prediction of multiple attributes
- **Real-time Processing**: Browser-based inference with TensorFlow.js
- **Interactive GUI**: Modern React interface with real-time preview
- **Conditional Logic**: Task-specific predictions based on detected nationality

## 🏗️ Architecture

### CNN Layers
- 4 Convolutional layers (32, 64, 128, 256 filters)
- Batch normalization and dropout regularization
- Global average pooling
- Dense layers with multi-task outputs

### Prediction Logic
- **Indian**: Nationality + Emotion + Age + Dress Color
- **US**: Nationality + Emotion + Age
- **African**: Nationality + Emotion + Dress Color
- **Others**: Nationality + Emotion only

## 📋 Prerequisites

- Node.js (v14 or higher)
- npm or yarn package manager
- Modern web browser with WebGL support

## 🛠️ Installation

1. **Download and extract the project files**

2. **Install dependencies:**
   ```bash
   cd cnn-nationality-detection
   npm install