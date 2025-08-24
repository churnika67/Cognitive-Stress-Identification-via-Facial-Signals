"""
Main application entry point for the modern stress detection system.
"""

import argparse
import sys
import cv2
from pathlib import Path
from typing import Optional
import signal

from .config.settings import Config
from .models.emotion_classifier import EmotionClassifier
from .models.stress_analyzer import StressAnalyzer
from .utils.face_detector import FaceDetector
from .utils.blink_detector import BlinkDetector
from .utils.visualization import Visualizer
from .utils.logger import get_logger, PerformanceLogger

logger = get_logger(__name__)

class StressDetectionSystem:
    """Main stress detection system orchestrating all components."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the stress detection system."""
        logger.info("Initializing Stress Detection System v2.0")
        
        # Load configuration
        self.config = Config(config_path)
        
        # Initialize components
        self.face_detector = FaceDetector(self.config)
        self.emotion_classifier = EmotionClassifier(self.config)
        self.stress_analyzer = StressAnalyzer(self.config)
        self.blink_detector = BlinkDetector(self.config)
        self.visualizer = Visualizer(self.config)
        
        # System state
        self.running = False
        self.frame_count = 0
        
        # Load models
        self._load_models()
        
        # Setup graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _load_models(self) -> bool:
        """Load all required models."""
        logger.info("Loading models...")
        
        try:
            # Load emotion classifier
            emotion_loaded = self.emotion_classifier.load_model()
            if not emotion_loaded:
                logger.warning("Emotion classifier not loaded - creating new model")
            
            logger.info("All models loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            return False
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        logger.info(f"Received signal {signum}, shutting down...")
        self.running = False
    
    def start_realtime_detection(self, camera_index: int = 0) -> None:
        """Start real-time stress detection from camera."""
        logger.info(f"Starting real-time detection with camera {camera_index}")
        
        # Initialize video capture
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            logger.error(f"Cannot open camera {camera_index}")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.video.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.video.frame_height)
        cap.set(cv2.CAP_PROP_FPS, self.config.video.fps)
        
        self.running = True
        logger.info("Real-time detection started. Press 'q' to quit, 'r' to reset")
        
        try:
            while self.running:
                with PerformanceLogger(logger, "frame_processing"):
                    ret, frame = cap.read()
                    
                    if not ret:
                        logger.warning("Failed to read frame from camera")
                        break
                    
                    # Flip frame horizontally if configured
                    if self.config.video.flip_horizontal:
                        frame = cv2.flip(frame, 1)
                    
                    # Process frame
                    processed_frame = self._process_frame(frame)
                    
                    # Display results
                    cv2.imshow("Stress Detection System", processed_frame)
                    
                    # Handle keyboard input
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        logger.info("User requested quit")
                        break
                    elif key == ord('r'):
                        logger.info("Resetting stress analysis")
                        self._reset_analysis()
                    elif key == ord('s'):
                        # Save screenshot
                        screenshot_path = f"screenshot_{self.frame_count}.png"
                        cv2.imwrite(screenshot_path, processed_frame)
                        logger.info(f"Screenshot saved: {screenshot_path}")
                    
                    self.frame_count += 1
        
        except Exception as e:
            logger.error(f"Error during real-time detection: {e}")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            logger.info("Real-time detection stopped")
    
    def _process_frame(self, frame) -> cv2.Mat:
        """Process a single frame for stress detection."""
        try:
            # Detect faces
            faces = self.face_detector.detect_faces(frame)
            
            if not faces:
                # No faces detected
                cv2.putText(frame, "No face detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                return frame
            
            # Process each detected face
            for face in faces:
                # Extract face region for emotion analysis
                face_region = self.face_detector.extract_face_region(frame, face)
                
                # Analyze emotion
                emotion, emotion_confidence = self.emotion_classifier.predict_emotion(face_region)
                
                # Extract landmarks
                landmarks = self.face_detector.extract_landmarks(frame, face)
                
                if landmarks is not None:
                    # Eyebrow analysis
                    left_eyebrow, right_eyebrow = self.face_detector.get_eyebrow_landmarks(landmarks)
                    eyebrow_distance = self.stress_analyzer.calculate_eyebrow_distance(
                        left_eyebrow, right_eyebrow
                    )
                    eyebrow_stress = self.stress_analyzer.normalize_eyebrow_distance(eyebrow_distance)
                    
                    # Eye analysis for blink detection
                    left_eye, right_eye = self.face_detector.get_eye_landmarks(landmarks)
                    left_ear = self.face_detector.calculate_eye_aspect_ratio(left_eye)
                    right_ear = self.face_detector.calculate_eye_aspect_ratio(right_eye)
                    
                    blink_detected, blink_info = self.blink_detector.process_frame(left_ear, right_ear)
                    
                    # Analyze emotion stress
                    emotion_stress_label, emotion_stress = self.stress_analyzer.analyze_emotion_stress(
                        emotion, emotion_confidence
                    )
                    
                    # Calculate combined stress
                    combined_stress, stress_label = self.stress_analyzer.calculate_combined_stress(
                        eyebrow_stress, emotion_stress, emotion_confidence
                    )
                    
                    # Draw landmarks
                    frame = self.face_detector.draw_landmarks(frame, landmarks)
                    
                    # Draw comprehensive stress information
                    frame = self.visualizer.draw_stress_info(
                        frame, emotion, emotion_confidence,
                        combined_stress, stress_label, blink_info
                    )
                    
                    # Draw stress gauge
                    frame = self.visualizer.draw_stress_gauge(frame, combined_stress)
                    
                    # Log detailed metrics periodically
                    if self.frame_count % 30 == 0:  # Every second at 30 FPS
                        self._log_metrics(emotion, emotion_confidence, combined_stress, blink_info)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error processing frame: {e}")
            cv2.putText(frame, f"Processing Error: {str(e)[:50]}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            return frame
    
    def _log_metrics(self, emotion: str, emotion_conf: float, stress: float, blink_info: dict):
        """Log detailed metrics for analysis."""
        logger.info(
            f"Frame {self.frame_count}: "
            f"Emotion={emotion}({emotion_conf:.2f}), "
            f"Stress={stress:.2f}, "
            f"Blinks={blink_info.get('total_blinks', 0)}, "
            f"EAR={blink_info.get('avg_ear', 0):.3f}"
        )
    
    def _reset_analysis(self):
        """Reset all analysis components."""
        self.stress_analyzer.reset_history()
        self.blink_detector.reset_counters()
        logger.info("Analysis reset completed")
    
    def process_video_file(self, video_path: str, output_path: Optional[str] = None) -> bool:
        """Process a video file for stress detection."""
        logger.info(f"Processing video file: {video_path}")
        
        if not Path(video_path).exists():
            logger.error(f"Video file not found: {video_path}")
            return False
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video file: {video_path}")
            return False
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Setup output video writer if requested
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        
        logger.info(f"Processing {total_frames} frames at {fps} FPS")
        
        frame_num = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                processed_frame = self._process_frame(frame)
                
                # Write to output if configured
                if out:
                    out.write(processed_frame)
                
                frame_num += 1
                if frame_num % 100 == 0:
                    progress = (frame_num / total_frames) * 100
                    logger.info(f"Processing progress: {progress:.1f}%")
        
        except Exception as e:
            logger.error(f"Error processing video: {e}")
            return False
        
        finally:
            cap.release()
            if out:
                out.release()
        
        logger.info(f"Video processing completed. Processed {frame_num} frames.")
        return True
    
    def generate_report(self, output_path: str = "stress_report.png") -> bool:
        """Generate a comprehensive stress analysis report."""
        logger.info("Generating stress analysis report...")
        
        try:
            stress_metrics = self.stress_analyzer.get_stress_metrics()
            blink_stats = self.blink_detector.get_blink_statistics()
            
            # Create report with visualizations
            success = self.visualizer.save_stress_report(
                list(self.stress_analyzer.stress_history),
                {},  # Emotion counts would need to be tracked
                output_path
            )
            
            if success:
                logger.info(f"Report saved to: {output_path}")
            else:
                logger.error("Failed to generate report")
            
            return success
            
        except Exception as e:
            logger.error(f"Error generating report: {e}")
            return False

def main():
    """Main entry point for command line interface."""
    parser = argparse.ArgumentParser(
        description="Modern Stress Detection System v2.0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --mode realtime                    # Start real-time detection
  %(prog)s --mode video --input video.mp4    # Process video file
  %(prog)s --camera 1                        # Use camera index 1
  %(prog)s --config custom_config.yaml       # Use custom configuration
        """
    )
    
    parser.add_argument("--mode", choices=["realtime", "video"], default="realtime",
                       help="Detection mode")
    parser.add_argument("--input", help="Input video file (for video mode)")
    parser.add_argument("--output", help="Output video file (optional)")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--config", help="Path to configuration file")
    parser.add_argument("--report", help="Generate report and save to file")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Setup logging level
    if args.verbose:
        import logging
        logging.getLogger("stress_detector").setLevel(logging.DEBUG)
    
    try:
        # Initialize system
        system = StressDetectionSystem(args.config)
        
        # Execute based on mode
        if args.mode == "realtime":
            system.start_realtime_detection(args.camera)
        elif args.mode == "video":
            if not args.input:
                logger.error("Video file path required for video mode")
                return 1
            success = system.process_video_file(args.input, args.output)
            if not success:
                return 1
        
        # Generate report if requested
        if args.report:
            system.generate_report(args.report)
        
        logger.info("Application completed successfully")
        return 0
        
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
        return 0
    except Exception as e:
        logger.error(f"Application error: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())