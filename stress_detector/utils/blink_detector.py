"""
Modern blink detection using Eye Aspect Ratio (EAR).
"""

import logging
from typing import Tuple, Dict
from collections import deque
import numpy as np

from ..config.settings import Config

logger = logging.getLogger(__name__)

class BlinkDetector:
    """Detects blinks using Eye Aspect Ratio analysis."""
    
    def __init__(self, config: Config, history_size: int = 30):
        self.config = config
        self.ear_history: deque = deque(maxlen=history_size)
        self.blink_counter = 0
        self.total_blinks = 0
        self.consecutive_frames = 0
        
        # Dynamic thresholds
        self.ear_threshold = config.stress.blink_threshold
        self.consecutive_frame_threshold = config.stress.consecutive_frames
        
    def update_ear_threshold(self) -> None:
        """Dynamically update EAR threshold based on history."""
        if len(self.ear_history) < 10:
            return
        
        ears = np.array(self.ear_history)
        mean_ear = np.mean(ears)
        std_ear = np.std(ears)
        
        # Set threshold as mean - 2*std (captures ~95% of normal values)
        new_threshold = max(0.15, mean_ear - 2 * std_ear)
        
        # Smooth threshold updates
        self.ear_threshold = 0.9 * self.ear_threshold + 0.1 * new_threshold
    
    def process_frame(self, left_ear: float, right_ear: float) -> Tuple[bool, Dict[str, float]]:
        """Process a single frame's EAR values."""
        # Calculate average EAR
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Store in history
        self.ear_history.append(avg_ear)
        
        # Update threshold periodically
        if len(self.ear_history) % 30 == 0:
            self.update_ear_threshold()
        
        # Detect blink
        blink_detected = False
        
        if avg_ear < self.ear_threshold:
            self.consecutive_frames += 1
        else:
            # Check if we had a blink sequence
            if self.consecutive_frames >= self.consecutive_frame_threshold:
                self.total_blinks += 1
                blink_detected = True
                logger.debug(f"Blink detected! Total: {self.total_blinks}")
            
            self.consecutive_frames = 0
        
        # Calculate blink rate (blinks per minute)
        blink_rate = self.calculate_blink_rate()
        
        return blink_detected, {
            'avg_ear': avg_ear,
            'threshold': self.ear_threshold,
            'consecutive_frames': self.consecutive_frames,
            'total_blinks': self.total_blinks,
            'blink_rate': blink_rate
        }
    
    def calculate_blink_rate(self) -> float:
        """Calculate blinks per minute based on recent history."""
        # Assume 30 FPS, so 1800 frames = 1 minute
        frames_per_minute = 1800
        current_frames = len(self.ear_history)
        
        if current_frames == 0:
            return 0.0
        
        # Estimate blinks per minute
        time_factor = frames_per_minute / current_frames
        blink_rate = self.total_blinks * time_factor
        
        return min(blink_rate, 100.0)  # Cap at reasonable maximum
    
    def analyze_stress_from_blinks(self) -> Tuple[str, float]:
        """Analyze stress level based on blink patterns."""
        blink_rate = self.calculate_blink_rate()
        
        # Normal blink rate is 12-20 blinks per minute
        if blink_rate < 8:
            return "Very Low Blink Rate (Possible Focus/Stress)", 0.7
        elif blink_rate > 25:
            return "High Blink Rate (Possible Stress/Fatigue)", 0.6
        elif 12 <= blink_rate <= 20:
            return "Normal Blink Rate", 0.2
        else:
            return "Slightly Abnormal Blink Rate", 0.4
    
    def get_blink_statistics(self) -> Dict[str, float]:
        """Get comprehensive blink statistics."""
        if not self.ear_history:
            return {
                'total_blinks': 0,
                'blink_rate': 0.0,
                'avg_ear': 0.0,
                'ear_std': 0.0,
                'threshold': self.ear_threshold
            }
        
        ears = np.array(self.ear_history)
        
        return {
            'total_blinks': self.total_blinks,
            'blink_rate': self.calculate_blink_rate(),
            'avg_ear': float(np.mean(ears)),
            'ear_std': float(np.std(ears)),
            'threshold': self.ear_threshold,
            'samples': len(self.ear_history)
        }
    
    def reset_counters(self) -> None:
        """Reset all blink counters and history."""
        self.ear_history.clear()
        self.blink_counter = 0
        self.total_blinks = 0
        self.consecutive_frames = 0
        logger.info("Blink detector counters reset")
    
    def is_drowsy(self) -> Tuple[bool, str]:
        """Detect drowsiness based on blink patterns."""
        if len(self.ear_history) < 10:
            return False, "Insufficient data"
        
        recent_ears = list(self.ear_history)[-10:]
        avg_recent_ear = np.mean(recent_ears)
        
        # Drowsiness indicators
        if avg_recent_ear < 0.2:
            return True, "Eyes consistently closed/nearly closed"
        
        blink_rate = self.calculate_blink_rate()
        if blink_rate < 5:
            return True, "Very low blink rate (possible micro-sleep)"
        
        return False, "Normal alertness"