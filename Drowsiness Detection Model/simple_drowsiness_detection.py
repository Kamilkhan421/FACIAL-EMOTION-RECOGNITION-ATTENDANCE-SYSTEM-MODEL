import cv2
import numpy as np
import time
from ultralytics import YOLO

class SimpleDrowsinessDetection:
    def __init__(self):
        """Initialize the drowsiness detection system"""
        # Load OpenCV models
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        
        # Load YOLO for person detection
        try:
            self.yolo_model = YOLO('yolov8n.pt')
        except:
            print("Warning: YOLO model not available, using OpenCV person detection")
            self.yolo_model = None
        
        # Drowsiness parameters
        self.eye_ar_threshold = 0.3
        self.consecutive_frames = 0
        self.drowsy_threshold = 3
        
        # Statistics
        self.total_frames = 0
        self.drowsy_frames = 0
        
    def detect_faces(self, frame):
        """Detect faces in the frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        return faces, gray
    
    def detect_eyes(self, face_roi, gray):
        """Detect eyes within a face region"""
        eyes = self.eye_cascade.detectMultiScale(face_roi, 1.1, 4)
        return eyes
    
    def calculate_eye_aspect_ratio(self, eyes):
        """Calculate eye aspect ratio for drowsiness detection"""
        if len(eyes) < 2:
            return 0.0
        
        # Sort eyes by x-coordinate (left to right)
        eyes = sorted(eyes, key=lambda x: x[0])
        
        # Calculate average eye aspect ratio
        total_ar = 0
        for (ex, ey, ew, eh) in eyes[:2]:  # Use first 2 eyes
            # Aspect ratio: height / width
            ar = eh / ew if ew > 0 else 0
            total_ar += ar
        
        return total_ar / len(eyes[:2])
    
    def is_drowsy(self, eye_ar):
        """Determine if person is drowsy based on eye aspect ratio"""
        if eye_ar < self.eye_ar_threshold:
            self.consecutive_frames += 1
        else:
            self.consecutive_frames = 0
        
        return self.consecutive_frames >= self.drowsy_threshold
    
    def process_frame(self, frame):
        """Process a single frame for drowsiness detection"""
        self.total_frames += 1
        
        # Detect faces
        faces, gray = self.detect_faces(frame)
        
        drowsy_count = 0
        total_people = len(faces)
        
        for (x, y, w, h) in faces:
            # Extract face region
            face_roi = gray[y:y+h, x:x+w]
            
            # Detect eyes
            eyes = self.detect_eyes(face_roi, gray)
            
            # Calculate eye aspect ratio
            eye_ar = self.calculate_eye_aspect_ratio(eyes)
            
            # Determine drowsiness
            is_drowsy = self.is_drowsy(eye_ar)
            
            if is_drowsy:
                drowsy_count += 1
                self.drowsy_frames += 1
            
            # Draw bounding box
            color = (0, 0, 255) if is_drowsy else (0, 255, 0)  # Red for drowsy, green for awake
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Add label
            status = "DROWSY" if is_drowsy else "AWAKE"
            cv2.putText(frame, f"{status} (EAR: {eye_ar:.2f})", 
                       (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw eye rectangles
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 0, 0), 1)
        
        return {
            'total_people': total_people,
            'drowsy_count': drowsy_count,
            'frame': frame,
            'eye_ar': eye_ar if total_people > 0 else 0
        }
    
    def get_statistics(self):
        """Get detection statistics"""
        drowsy_percentage = (self.drowsy_frames / self.total_frames * 100) if self.total_frames > 0 else 0
        
        return {
            'total_frames': self.total_frames,
            'drowsy_frames': self.drowsy_frames,
            'drowsy_percentage': drowsy_percentage
        }
    
    def run_camera_detection(self):
        """Run real-time drowsiness detection using webcam"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Starting drowsiness detection...")
        print("Press 'q' to quit, 's' to show statistics")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            results = self.process_frame(frame)
            
            # Display frame
            cv2.imshow('Drowsiness Detection', results['frame'])
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                stats = self.get_statistics()
                print(f"\nStatistics:")
                print(f"Total Frames: {stats['total_frames']}")
                print(f"Drowsy Frames: {stats['drowsy_frames']}")
                print(f"Drowsiness Rate: {stats['drowsy_percentage']:.2f}%")
        
        cap.release()
        cv2.destroyAllWindows()
    
    def process_video(self, video_path):
        """Process a video file for drowsiness detection"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"Processing video: {total_frames} frames at {fps} FPS")
        
        frame_count = 0
        drowsy_frames = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process every 10th frame for speed
            if frame_count % 10 == 0:
                results = self.process_frame(frame)
                if results['drowsy_count'] > 0:
                    drowsy_frames += 1
                
                # Show progress
                if frame_count % 100 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"Progress: {progress:.1f}% - Drowsy frames: {drowsy_frames}")
        
        cap.release()
        
        # Final statistics
        final_stats = self.get_statistics()
        print(f"\nVideo Analysis Complete:")
        print(f"Total Frames Processed: {final_stats['total_frames']}")
        print(f"Drowsy Frames: {final_stats['drowsy_frames']}")
        print(f"Drowsiness Rate: {final_stats['drowsy_percentage']:.2f}%")
        
        return final_stats

def main():
    """Main function to run the drowsiness detection system"""
    print("🚗 Simple Drowsiness Detection System")
    print("=" * 50)
    
    detector = SimpleDrowsinessDetection()
    
    while True:
        print("\nChoose an option:")
        print("1. Run real-time camera detection")
        print("2. Process video file")
        print("3. Show statistics")
        print("4. Exit")
        
        choice = input("Enter your choice (1-4): ").strip()
        
        if choice == '1':
            print("Starting camera detection...")
            detector.run_camera_detection()
            
        elif choice == '2':
            video_path = input("Enter video file path: ").strip()
            if video_path and os.path.exists(video_path):
                detector.process_video(video_path)
            else:
                print("Invalid video path!")
                
        elif choice == '3':
            stats = detector.get_statistics()
            print(f"\nCurrent Statistics:")
            print(f"Total Frames: {stats['total_frames']}")
            print(f"Drowsy Frames: {stats['drowsy_frames']}")
            print(f"Drowsiness Rate: {stats['drowsy_percentage']:.2f}%")
            
        elif choice == '4':
            print("Goodbye!")
            break
            
        else:
            print("Invalid choice! Please enter 1-4.")

if __name__ == "__main__":
    import os
    main()
