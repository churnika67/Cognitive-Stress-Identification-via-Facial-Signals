"""
Visualization utilities for stress detection system.
"""

import logging
from typing import Tuple, Dict, Optional
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from ..config.settings import Config

logger = logging.getLogger(__name__)

class Visualizer:
    """Handles all visualization tasks for the stress detection system."""
    
    def __init__(self, config: Config):
        self.config = config
        
    def draw_stress_info(self, 
                        frame: np.ndarray,
                        emotion: str,
                        emotion_confidence: float,
                        stress_level: float,
                        stress_label: str,
                        blink_info: Optional[Dict] = None) -> np.ndarray:
        """Draw comprehensive stress information on frame."""
        try:
            # Define colors based on stress level
            if stress_level >= 0.75:
                color = (0, 0, 255)  # Red for high stress
            elif stress_level >= 0.5:
                color = (0, 165, 255)  # Orange for moderate stress
            else:
                color = (0, 255, 0)  # Green for low stress
            
            y_offset = 30
            font = self.config.ui.font
            font_scale = self.config.ui.font_scale
            thickness = self.config.ui.line_thickness
            
            # Draw emotion
            emotion_text = f"Emotion: {emotion} ({emotion_confidence:.2f})"
            cv2.putText(frame, emotion_text, (10, y_offset), 
                       font, font_scale, self.config.ui.color_green, thickness)
            y_offset += 25
            
            # Draw stress level
            stress_text = f"Stress: {stress_label} ({int(stress_level * 100)}%)"
            cv2.putText(frame, stress_text, (10, y_offset), 
                       font, font_scale, color, thickness)
            y_offset += 25
            
            # Draw blink information if available
            if blink_info:
                blink_text = f"Blinks: {blink_info.get('total_blinks', 0)} " \
                           f"(Rate: {blink_info.get('blink_rate', 0):.1f}/min)"
                cv2.putText(frame, blink_text, (10, y_offset), 
                           font, font_scale, self.config.ui.color_green, thickness)
                y_offset += 25
                
                ear_text = f"EAR: {blink_info.get('avg_ear', 0):.3f}"
                cv2.putText(frame, ear_text, (10, y_offset), 
                           font, font_scale, self.config.ui.color_green, thickness)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error drawing stress info: {e}")
            return frame
    
    def draw_stress_gauge(self, 
                         frame: np.ndarray, 
                         stress_level: float,
                         position: Tuple[int, int] = (400, 50),
                         size: int = 100) -> np.ndarray:
        """Draw a circular stress gauge on the frame."""
        try:
            center_x, center_y = position
            radius = size // 2
            
            # Draw background circle
            cv2.circle(frame, (center_x, center_y), radius, (100, 100, 100), 3)
            
            # Calculate angle for stress level (0-180 degrees)
            angle = int(180 * (1 - stress_level))  # Invert so high stress is at top
            
            # Convert to radians for calculation
            angle_rad = np.radians(angle)
            
            # Calculate needle end point
            end_x = int(center_x + (radius - 10) * np.cos(angle_rad))
            end_y = int(center_y - (radius - 10) * np.sin(angle_rad))
            
            # Draw needle
            color = self._get_stress_color(stress_level)
            cv2.line(frame, (center_x, center_y), (end_x, end_y), color, 4)
            
            # Draw center circle
            cv2.circle(frame, (center_x, center_y), 8, color, -1)
            
            # Add labels
            cv2.putText(frame, "Low", (center_x - 60, center_y + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            cv2.putText(frame, "High", (center_x + 30, center_y + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error drawing stress gauge: {e}")
            return frame
    
    def _get_stress_color(self, stress_level: float) -> Tuple[int, int, int]:
        """Get color based on stress level."""
        if stress_level >= 0.75:
            return (0, 0, 255)  # Red
        elif stress_level >= 0.5:
            return (0, 165, 255)  # Orange
        elif stress_level >= 0.25:
            return (0, 255, 255)  # Yellow
        else:
            return (0, 255, 0)  # Green
    
    def create_stress_plot(self, 
                          stress_history: list, 
                          title: str = "Stress Level Over Time") -> np.ndarray:
        """Create a plot of stress levels over time."""
        try:
            fig = Figure(figsize=(10, 6))
            canvas = FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            
            if stress_history:
                x = range(len(stress_history))
                ax.plot(x, stress_history, 'b-', linewidth=2, label='Stress Level')
                ax.axhline(y=0.75, color='r', linestyle='--', alpha=0.7, label='High Stress')
                ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.7, label='Moderate Stress')
                ax.axhline(y=0.25, color='y', linestyle='--', alpha=0.7, label='Mild Stress')
            
            ax.set_title(title)
            ax.set_xlabel('Time (frames)')
            ax.set_ylabel('Stress Level')
            ax.set_ylim(0, 1)
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Convert plot to numpy array
            canvas.draw()
            buf = np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8)
            buf = buf.reshape(canvas.get_width_height()[::-1] + (3,))
            
            # Convert RGB to BGR for OpenCV
            plot_image = cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)
            
            plt.close(fig)
            return plot_image
            
        except Exception as e:
            logger.error(f"Error creating stress plot: {e}")
            return np.zeros((300, 600, 3), dtype=np.uint8)
    
    def create_emotion_pie_chart(self, emotion_counts: Dict[str, int]) -> np.ndarray:
        """Create a pie chart of emotion distribution."""
        try:
            if not emotion_counts:
                return np.zeros((400, 400, 3), dtype=np.uint8)
            
            fig = Figure(figsize=(6, 6))
            canvas = FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            
            emotions = list(emotion_counts.keys())
            counts = list(emotion_counts.values())
            
            colors = ['red', 'orange', 'brown', 'green', 'blue', 'purple', 'gray']
            ax.pie(counts, labels=emotions, colors=colors[:len(emotions)], autopct='%1.1f%%')
            ax.set_title('Emotion Distribution')
            
            # Convert to image
            canvas.draw()
            buf = np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8)
            buf = buf.reshape(canvas.get_width_height()[::-1] + (3,))
            
            chart_image = cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)
            
            plt.close(fig)
            return chart_image
            
        except Exception as e:
            logger.error(f"Error creating emotion pie chart: {e}")
            return np.zeros((400, 400, 3), dtype=np.uint8)
    
    def save_stress_report(self, 
                          stress_history: list,
                          emotion_counts: Dict[str, int],
                          filename: str = "stress_report.png") -> bool:
        """Save a comprehensive stress analysis report."""
        try:
            fig, ((ax1, ax2)) = plt.subplots(2, 1, figsize=(12, 10))
            
            # Stress timeline
            if stress_history:
                ax1.plot(stress_history, 'b-', linewidth=2)
                ax1.axhline(y=0.75, color='r', linestyle='--', alpha=0.7)
                ax1.axhline(y=0.5, color='orange', linestyle='--', alpha=0.7)
                ax1.set_title('Stress Level Timeline')
                ax1.set_ylabel('Stress Level')
                ax1.set_ylim(0, 1)
                ax1.grid(True, alpha=0.3)
            
            # Emotion distribution
            if emotion_counts:
                emotions = list(emotion_counts.keys())
                counts = list(emotion_counts.values())
                ax2.bar(emotions, counts)
                ax2.set_title('Emotion Distribution')
                ax2.set_ylabel('Frequency')
            
            plt.tight_layout()
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Stress report saved as {filename}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving stress report: {e}")
            return False