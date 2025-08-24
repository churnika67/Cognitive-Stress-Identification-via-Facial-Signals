"""
Modern face detection and landmark extraction using dlib and OpenCV.
"""

import logging
from typing import List, Tuple, Optional, Dict
import cv2
import dlib
import numpy as np
from imutils import face_utils

from ..config.settings import Config

logger = logging.getLogger(__name__)

class FaceDetector:
    """Modern face detection with landmark extraction."""
    
    def __init__(self, config: Config):
        self.config = config
        self.detector = dlib.get_frontal_face_detector()
        self.predictor: Optional[dlib.shape_predictor] = None
        self._load_predictor()
    
    def _load_predictor(self) -> bool:
        """Load the facial landmark predictor."""
        try:
            self.predictor = dlib.shape_predictor(
                self.config.model.landmarks_model_path
            )
            logger.info("Facial landmark predictor loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to load landmark predictor: {e}")
            logger.error("Please ensure shape_predictor_68_face_landmarks.dat is in the assets folder")
            return False
    
    def detect_faces(self, frame: np.ndarray) -> List[dlib.rectangle]:
        """Detect faces in the frame."""
        if frame is None or frame.size == 0:
            return []
        
        try:
            # Convert to grayscale for detection
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
            
            # Enhance contrast for better detection
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            
            # Detect faces
            faces = self.detector(enhanced, 0)
            
            return faces
        
        except Exception as e:
            logger.error(f"Error detecting faces: {e}")
            return []
    
    def extract_landmarks(self, 
                         frame: np.ndarray, 
                         face_rect: dlib.rectangle) -> Optional[np.ndarray]:
        """Extract facial landmarks for a detected face."""
        if self.predictor is None:
            return None
        
        try:
            # Convert to grayscale if needed
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
            
            # Get landmarks
            shape = self.predictor(gray, face_rect)
            landmarks = face_utils.shape_to_np(shape)
            
            return landmarks
        
        except Exception as e:
            logger.error(f"Error extracting landmarks: {e}")
            return None
    
    def get_eyebrow_landmarks(self, landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract left and right eyebrow landmarks."""
        try:
            # Get eyebrow indices
            (left_start, left_end) = face_utils.FACIAL_LANDMARKS_IDXS["left_eyebrow"]
            (right_start, right_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eyebrow"]
            
            left_eyebrow = landmarks[left_start:left_end]
            right_eyebrow = landmarks[right_start:right_end]
            
            return left_eyebrow, right_eyebrow
        
        except Exception as e:
            logger.error(f"Error extracting eyebrows: {e}")
            return np.array([]), np.array([])
    
    def get_eye_landmarks(self, landmarks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract left and right eye landmarks."""
        try:
            (left_start, left_end) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
            (right_start, right_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
            
            left_eye = landmarks[left_start:left_end]
            right_eye = landmarks[right_start:right_end]
            
            return left_eye, right_eye
        
        except Exception as e:
            logger.error(f"Error extracting eyes: {e}")
            return np.array([]), np.array([])
    
    def calculate_eye_aspect_ratio(self, eye: np.ndarray) -> float:
        """Calculate Eye Aspect Ratio (EAR) for blink detection."""
        try:
            # Compute vertical distances
            A = np.linalg.norm(eye[1] - eye[5])
            B = np.linalg.norm(eye[2] - eye[4])
            
            # Compute horizontal distance
            C = np.linalg.norm(eye[0] - eye[3])
            
            # Calculate EAR
            ear = (A + B) / (2.0 * C)
            
            return float(ear)
        
        except Exception as e:
            logger.error(f"Error calculating EAR: {e}")
            return 0.0
    
    def extract_face_region(self, 
                           frame: np.ndarray, 
                           face_rect: dlib.rectangle,
                           padding: int = 20) -> np.ndarray:
        """Extract face region from frame."""
        try:
            # Convert dlib rectangle to bounding box
            (x, y, w, h) = face_utils.rect_to_bb(face_rect)
            
            # Add padding
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(frame.shape[1] - x, w + 2 * padding)
            h = min(frame.shape[0] - y, h + 2 * padding)
            
            # Extract face region
            face_region = frame[y:y+h, x:x+w]
            
            return face_region
        
        except Exception as e:
            logger.error(f"Error extracting face region: {e}")
            return np.array([])
    
    def draw_landmarks(self, 
                      frame: np.ndarray, 
                      landmarks: np.ndarray,
                      points_to_draw: List[str] = None) -> np.ndarray:
        """Draw facial landmarks on frame."""
        if points_to_draw is None:
            points_to_draw = ["left_eyebrow", "right_eyebrow", "left_eye", "right_eye"]
        
        try:
            for feature in points_to_draw:
                if feature in face_utils.FACIAL_LANDMARKS_IDXS:
                    (start, end) = face_utils.FACIAL_LANDMARKS_IDXS[feature]
                    feature_points = landmarks[start:end]
                    
                    # Draw convex hull
                    hull = cv2.convexHull(feature_points)
                    cv2.drawContours(frame, [hull], -1, self.config.ui.color_green, 1)
            
            return frame
        
        except Exception as e:
            logger.error(f"Error drawing landmarks: {e}")
            return frame