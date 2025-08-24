"""
Basic usage example for the Modern Stress Detection System.
"""

import cv2
from stress_detector import Config, FaceDetector, EmotionClassifier, StressAnalyzer

def main():
    """Basic example of using the stress detection system."""
    
    # Initialize configuration
    config = Config()
    
    # Initialize components
    face_detector = FaceDetector(config)
    emotion_classifier = EmotionClassifier(config)
    stress_analyzer = StressAnalyzer(config)
    
    # Load emotion model (create new if not available)
    emotion_classifier.load_model()
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    
    print("Starting basic stress detection demo...")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect faces
        faces = face_detector.detect_faces(frame)
        
        for face in faces:
            # Extract face region
            face_region = face_detector.extract_face_region(frame, face)
            
            # Predict emotion
            emotion, confidence = emotion_classifier.predict_emotion(face_region)
            
            # Extract landmarks for stress analysis
            landmarks = face_detector.extract_landmarks(frame, face)
            
            if landmarks is not None:
                # Get eyebrows
                left_eyebrow, right_eyebrow = face_detector.get_eyebrow_landmarks(landmarks)
                
                # Calculate eyebrow distance
                eyebrow_distance = stress_analyzer.calculate_eyebrow_distance(
                    left_eyebrow, right_eyebrow
                )
                
                # Analyze emotion for stress
                emotion_stress_label, emotion_stress = stress_analyzer.analyze_emotion_stress(
                    emotion, confidence
                )
                
                # Calculate combined stress
                combined_stress, stress_label = stress_analyzer.calculate_combined_stress(
                    eyebrow_distance, emotion_stress, confidence
                )
                
                # Draw results on frame
                y_pos = 30
                cv2.putText(frame, f"Emotion: {emotion} ({confidence:.2f})", 
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                y_pos += 25
                
                cv2.putText(frame, f"Stress: {stress_label} ({combined_stress:.2f})", 
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                # Draw landmarks
                face_detector.draw_landmarks(frame, landmarks)
        
        # Display frame
        cv2.imshow("Basic Stress Detection", frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Demo completed!")

if __name__ == "__main__":
    main()