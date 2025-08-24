"""
Modern Stress Detection Using Facial Analysis
============================================

A comprehensive system for detecting stress levels through facial expression analysis
and physiological indicators like eyebrow displacement and blink patterns.
"""

__version__ = "2.0.0"
__author__ = "Modernized Stress Detection Team"

from .models.emotion_classifier import EmotionClassifier
from .models.stress_analyzer import StressAnalyzer
from .utils.face_detector import FaceDetector
from .config.settings import Config

__all__ = [
    "EmotionClassifier",
    "StressAnalyzer", 
    "FaceDetector",
    "Config"
]