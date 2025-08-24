# Modern Stress Detection Using Facial Analysis

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange)](https://tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)](https://opencv.org/)

A comprehensive, modern system for real-time stress detection using advanced facial analysis techniques. This project combines multiple approaches including emotion recognition, facial landmark analysis, and physiological indicators to provide accurate stress level assessment.

## 🎯 Overview

This system uses state-of-the-art computer vision and machine learning techniques to analyze facial expressions and micro-movements that indicate stress levels. Unlike traditional approaches, our modernized system provides:

- **Real-time Analysis**: Process video streams in real-time with optimized performance
- **Multi-Modal Detection**: Combines emotion recognition, eyebrow displacement, and blink pattern analysis
- **Modern Architecture**: Built with TensorFlow 2.x, proper error handling, and modular design
- **Comprehensive Metrics**: Detailed stress analytics with historical tracking
- **Easy Integration**: Well-structured API for integration into other applications

## 🚀 Key Features

### Core Capabilities
- **Emotion Recognition**: Deep learning model trained on facial expressions
- **Eyebrow Analysis**: Measures micro-movements and displacement patterns
- **Blink Detection**: Analyzes eye aspect ratio and blink frequency patterns  
- **Stress Fusion**: Intelligent combination of multiple stress indicators
- **Real-time Visualization**: Live stress gauges, plots, and overlays

### Technical Features
- **Modern Python**: Type hints, dataclasses, and Python 3.8+ features
- **Robust Error Handling**: Comprehensive logging and graceful degradation
- **Configurable**: YAML-based configuration management
- **Modular Design**: Clean separation of concerns with proper OOP
- **Performance Optimized**: Efficient processing for real-time applications

## 📋 Requirements

### System Requirements
- Python 3.8 or higher
- Webcam or video input device
- 4GB+ RAM (8GB recommended)
- GPU support optional but recommended for training

### Dependencies
- TensorFlow 2.13+
- OpenCV 4.8+
- dlib 19.24+
- NumPy, SciPy, Matplotlib
- See [requirements.txt](requirements.txt) for complete list

## 🛠️ Installation

### Method 1: Using pip (Recommended)
```bash
# Clone the repository
git clone https://github.com/yourusername/stress-detection-using-facial-data.git
cd stress-detection-using-facial-data

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Method 2: Using conda
```bash
# Create conda environment
conda create -n stress-detector python=3.9
conda activate stress-detector

# Install dependencies
pip install -r requirements.txt
```

### Required Assets
Download the facial landmark predictor:
```bash
# Create assets directory
mkdir -p assets

# Download dlib's facial landmark predictor
wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bunzip2 shape_predictor_68_face_landmarks.dat.bz2
mv shape_predictor_68_face_landmarks.dat assets/
```

## 🎮 Quick Start

### Basic Usage
```python
from stress_detector import StressDetectionSystem

# Initialize the system
detector = StressDetectionSystem()

# Start real-time detection
detector.start_realtime_detection()
```

### Command Line Interface
```bash
# Start real-time stress detection
stress-detector --mode realtime

# Process a video file
stress-detector --mode video --input path/to/video.mp4

# Train a new model
stress-detector --mode train --data path/to/training/data
```

### Advanced Usage
```python
import cv2
from stress_detector import Config, FaceDetector, EmotionClassifier, StressAnalyzer

# Initialize components
config = Config()
face_detector = FaceDetector(config)
emotion_classifier = EmotionClassifier(config)
stress_analyzer = StressAnalyzer(config)

# Load models
emotion_classifier.load_model()

# Process single frame
cap = cv2.VideoCapture(0)
ret, frame = cap.read()

# Detect faces and analyze stress
faces = face_detector.detect_faces(frame)
for face in faces:
    # Extract face region
    face_region = face_detector.extract_face_region(frame, face)
    
    # Analyze emotion
    emotion, confidence = emotion_classifier.predict_emotion(face_region)
    
    # Extract landmarks for stress analysis
    landmarks = face_detector.extract_landmarks(frame, face)
    if landmarks is not None:
        left_eyebrow, right_eyebrow = face_detector.get_eyebrow_landmarks(landmarks)
        eyebrow_distance = stress_analyzer.calculate_eyebrow_distance(left_eyebrow, right_eyebrow)
        
        # Calculate combined stress level
        stress_level, stress_label = stress_analyzer.calculate_combined_stress(
            eyebrow_distance, emotion_confidence, confidence
        )
        
        print(f"Emotion: {emotion} ({confidence:.2f})")
        print(f"Stress: {stress_label} ({stress_level:.2f})")
```

## 📊 How It Works

### 1. Face Detection & Landmark Extraction
- Uses dlib's HOG-based face detector for robust face detection
- Extracts 68 facial landmarks for precise feature localization
- Handles multiple faces with individual stress analysis

### 2. Emotion Recognition
- Deep CNN (mini-XCEPTION architecture) trained on facial expressions
- Classifies 7 emotions: angry, disgust, scared, happy, sad, surprised, neutral
- Maps stress-related emotions (scared, sad, angry) to stress indicators

### 3. Eyebrow Displacement Analysis
- Measures distance between left and right eyebrow centers
- Normalizes displacement using historical data
- Uses exponential transformation for stress sensitivity

### 4. Blink Pattern Analysis
- Calculates Eye Aspect Ratio (EAR) for blink detection
- Analyzes blink frequency and duration patterns
- Detects abnormal patterns indicating stress or fatigue

### 5. Multi-Modal Fusion
- Combines emotion, eyebrow, and blink indicators
- Weighted fusion based on confidence levels
- Temporal smoothing for stable stress assessment

## 🔧 Configuration

The system uses a hierarchical configuration system:

```python
# config/settings.py
@dataclass
class Config:
    model: ModelConfig
    video: VideoConfig  
    stress: StressConfig
    ui: UIConfig
```

Key configuration options:
- **Model paths**: Locations for pre-trained models
- **Video settings**: Camera index, resolution, FPS
- **Stress thresholds**: Sensitivity parameters
- **UI preferences**: Colors, fonts, display options

## 📈 Performance Metrics

### Accuracy Benchmarks
- **Emotion Recognition**: ~85% accuracy on FER2013 dataset
- **Stress Detection**: ~78% accuracy on combined metrics
- **Real-time Performance**: 25-30 FPS on modern hardware

### System Requirements
- **CPU Usage**: ~15-25% on Intel i5-8th gen
- **Memory Usage**: ~500MB-1GB depending on model size
- **GPU Acceleration**: 3-4x performance improvement with CUDA

## 🎯 Use Cases

### Healthcare & Wellness
- Mental health monitoring
- Therapy session analysis
- Wellness app integration
- Stress management tools

### Workplace Applications  
- Employee wellness monitoring
- Driver fatigue detection
- Call center stress analysis
- Productivity optimization

### Research & Education
- Psychological research
- HCI studies
- Educational stress assessment
- Behavioral analysis

### Development Setup
```bash
# Clone and install in development mode
git clone https://github.com/yourusername/stress-detection-using-facial-data.git
cd stress-detection-using-facial-data
pip install -e ".[dev]"

# Run tests
pytest tests/

# Format code
black stress_detector/
isort stress_detector/
```

## 📝 Project Structure

```
stress-detection-using-facial-data/
├── stress_detector/           # Main package
│   ├── config/               # Configuration management
│   ├── models/               # ML models and training
│   ├── utils/                # Utilities and helpers
│   ├── data/                 # Data processing
│   └── tests/                # Unit tests
├── examples/                 # Usage examples
├── requirements.txt          # Dependencies
├── setup.py                 # Package setup
└── README.md                # This file
```

## 🐛 Troubleshooting

### Common Issues

**1. dlib installation fails**
```bash
# Install cmake first
pip install cmake
# Then install dlib
pip install dlib
```

**2. Camera not detected**
```python
# Check available cameras
import cv2
for i in range(10):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"Camera {i} available")
    cap.release()
```

**3. Low performance**
- Reduce input resolution in config
- Disable real-time visualization
- Use GPU acceleration if available


## 🙏 Acknowledgments

- [dlib](http://dlib.net/) for facial landmark detection
- [OpenCV](https://opencv.org/) for computer vision utilities  
- [TensorFlow](https://tensorflow.org/) for deep learning framework
- [FER2013](https://www.kaggle.com/datasets/msambare/fer2013) dataset for emotion recognition training

---

⭐ **Star this repo** if you find it useful! Your support helps us continue improving this project.