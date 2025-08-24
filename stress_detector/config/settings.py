"""
Configuration management for stress detection system.
"""

from dataclasses import dataclass
from typing import Tuple, Dict, Any
import os
from pathlib import Path

@dataclass
class ModelConfig:
    """Model-specific configuration."""
    emotion_model_path: str = "assets/emotion_model.h5"
    landmarks_model_path: str = "assets/shape_predictor_68_face_landmarks.dat"
    input_shape: Tuple[int, int, int] = (48, 48, 1)
    num_classes: int = 7
    batch_size: int = 32
    
@dataclass
class VideoConfig:
    """Video processing configuration."""
    camera_index: int = 0
    frame_width: int = 500
    frame_height: int = 500
    fps: int = 30
    flip_horizontal: bool = True
    
@dataclass
class StressConfig:
    """Stress detection parameters."""
    eyebrow_stress_threshold: float = 0.75
    blink_threshold: float = 0.3
    consecutive_frames: int = 5
    stress_emotions: Tuple[str, ...] = ("scared", "sad", "angry")
    
@dataclass
class UIConfig:
    """UI display settings."""
    font: int = 0  # cv2.FONT_HERSHEY_SIMPLEX
    font_scale: float = 0.5
    color_green: Tuple[int, int, int] = (0, 255, 0)
    color_red: Tuple[int, int, int] = (0, 0, 255)
    line_thickness: int = 2

class Config:
    """Main configuration class."""
    
    def __init__(self, config_path: str = None):
        self.base_dir = Path(__file__).parent.parent.parent
        self.assets_dir = self.base_dir / "assets"
        
        # Initialize configurations
        self.model = ModelConfig()
        self.video = VideoConfig()
        self.stress = StressConfig()
        self.ui = UIConfig()
        
        # Update paths to be absolute
        self.model.emotion_model_path = str(self.assets_dir / "emotion_model.h5")
        self.model.landmarks_model_path = str(self.assets_dir / "shape_predictor_68_face_landmarks.dat")
    
    @property
    def emotions_list(self) -> list[str]:
        """List of emotion labels."""
        return ["angry", "disgust", "scared", "happy", "sad", "surprised", "neutral"]
    
    def get_model_config(self) -> Dict[str, Any]:
        """Get model configuration as dictionary."""
        return {
            'input_shape': self.model.input_shape,
            'num_classes': self.model.num_classes,
            'batch_size': self.model.batch_size
        }