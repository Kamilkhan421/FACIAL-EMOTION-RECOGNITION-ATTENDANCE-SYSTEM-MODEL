import cv2
import numpy as np
import face_recognition
import os
import pandas as pd
from datetime import datetime, time
import time as time_module
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
import pickle
import json

class AttendanceSystem:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.known_face_emotions = []
        self.attendance_data = []
        self.start_time = time(9, 30)  # 9:30 AM
        self.end_time = time(10, 0)    # 10:00 AM
        
        # Emotion labels
        self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
        # Load pre-trained emotion model (we'll create this)
        self.emotion_model = self.load_emotion_model()
        
        # Load known faces
        self.load_known_faces()
        
    def load_emotion_model(self):
        """Load pre-trained emotion recognition model"""
        try:
            # For now, we'll use a simple CNN model
            # In practice, you'd load a pre-trained model like FER2013 or similar
            from tensorflow.keras.models import load_model
            model_path = "emotion_model.h5"
            if os.path.exists(model_path):
                return load_model(model_path)
            else:
                print("Emotion model not found. Using default predictions.")
                return None
        except:
            print("Using default emotion predictions.")
            return None
    
    def load_known_faces(self):
        """Load known face encodings from images"""
        known_faces_dir = "known_faces"
        if not os.path.exists(known_faces_dir):
            os.makedirs(known_faces_dir)
            print(f"Created {known_faces_dir} directory. Please add student photos there.")
            return
            
        for filename in os.listdir(known_faces_dir):
            if filename.endswith((".jpg", ".jpeg", ".png")):
                # Extract name from filename (remove extension)
                name = os.path.splitext(filename)[0]
                
                # Load image and compute encoding
                image_path = os.path.join(known_faces_dir, filename)
                image = face_recognition.load_image_file(image_path)
                face_encodings = face_recognition.face_encodings(image)
                
                if face_encodings:
                    self.known_face_encodings.append(face_encodings[0])
                    self.known_face_names.append(name)
                    self.known_face_emotions.append("Unknown")
                    print(f"Loaded face for: {name}")
    
    def predict_emotion(self, face_image):
        """Predict emotion from face image"""
        if self.emotion_model is None:
            # Simple random prediction for demo
            return np.random.choice(self.emotion_labels)
        
        try:
            # Preprocess image for model
            face_resized = cv2.resize(face_image, (48, 48))
            face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            face_normalized = face_gray.astype('float32') / 255.0
            face_reshaped = face_normalized.reshape(1, 48, 48, 1)
            
            # Predict emotion
            predictions = self.emotion_model.predict(face_reshaped)
            emotion_idx = np.argmax(predictions[0])
            return self.emotion_labels[emotion_idx]
        except:
            return "Unknown"
    
    def is_attendance_time(self):
        """Check if current time is within attendance window"""
        current_time = datetime.now().time()
        return self.start_time <= current_time <= self.end_time
    
    def mark_attendance(self, name, emotion, status="Present"):
        """Mark attendance for a student"""
        current_time = datetime.now()
        
        # Check if already marked today
        today = current_time.date()
        existing_entry = None
        
        for entry in self.attendance_data:
            if (entry['name'] == name and 
                entry['date'] == today and 
                entry['time_slot'] == '9:30-10:00'):
                existing_entry = entry
                break
        
        if existing_entry is None:
            # New attendance entry
            attendance_entry = {
                'name': name,
                'date': today,
                'time': current_time.strftime('%H:%M:%S'),
                'time_slot': '9:30-10:00',
                'status': status,
                'emotion': emotion,
                'timestamp': current_time
            }
            self.attendance_data.append(attendance_entry)
            print(f"Marked {status}: {name} - Emotion: {emotion}")
        else:
            # Update existing entry
            existing_entry['emotion'] = emotion
            existing_entry['status'] = status
            print(f"Updated attendance for {name} - Emotion: {emotion}")
    
    def save_attendance_to_excel(self):
        """Save attendance data to Excel file"""
        if not self.attendance_data:
            print("No attendance data to save.")
            return
            
        # Create DataFrame
        df = pd.DataFrame(self.attendance_data)
        
        # Remove timestamp column for Excel (keep only readable columns)
        excel_df = df.drop('timestamp', axis=1)
        
        # Save to Excel
        filename = f"attendance_{datetime.now().strftime('%Y%m%d')}.xlsx"
        
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            excel_df.to_excel(writer, sheet_name='Attendance', index=False)
            
            # Get workbook and worksheet
            workbook = writer.book
            worksheet = writer.sheets['Attendance']
            
            # Style the header
            header_font = Font(bold=True, color="FFFFFF")
            header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
            
            for cell in worksheet[1]:
                cell.font = header_font
                cell.fill = header_fill
            
            # Auto-adjust column widths
            for column in worksheet.columns:
                max_length = 0
                column_letter = column[0].column_letter
                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                adjusted_width = min(max_length + 2, 50)
                worksheet.column_dimensions[column_letter].width = adjusted_width
        
        print(f"Attendance saved to {filename}")
        
        # Also save as CSV for backup
        csv_filename = f"attendance_{datetime.now().strftime('%Y%m%d')}.csv"
        excel_df.to_csv(csv_filename, index=False)
        print(f"Attendance also saved to {csv_filename}")
    
    def run_attendance_system(self):
        """Main attendance system loop"""
        print("Starting Attendance System...")
        print(f"System will run from {self.start_time} to {self.end_time}")
        print("Press 'q' to quit, 's' to save attendance data")
        
        # Initialize video capture
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        frame_count = 0
        process_every_n_frames = 3  # Process every 3rd frame for efficiency
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            frame_count += 1
            
            # Only process every nth frame for efficiency
            if frame_count % process_every_n_frames != 0:
                # Display frame without processing
                cv2.putText(frame, "Press 'q' to quit, 's' to save", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow('Attendance System', frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                elif cv2.waitKey(1) & 0xFF == ord('s'):
                    self.save_attendance_to_excel()
                continue
            
            # Check if it's attendance time
            if not self.is_attendance_time():
                cv2.putText(frame, "Outside attendance hours (9:30-10:00 AM)", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, "Press 'q' to quit", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow('Attendance System', frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            # Process frame for face detection
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            # Find faces in frame
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            
            # Process each face found
            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                # Scale back up face locations
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4
                
                # Check if face matches any known face
                matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding, tolerance=0.6)
                name = "Unknown"
                emotion = "Unknown"
                
                if True in matches:
                    first_match_index = matches.index(True)
                    name = self.known_face_names[first_match_index]
                    
                    # Extract face for emotion detection
                    face_image = frame[top:bottom, left:right]
                    if face_image.size > 0:
                        emotion = self.predict_emotion(face_image)
                    
                    # Mark attendance
                    self.mark_attendance(name, emotion, "Present")
                    
                    # Draw green box for known face
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                    cv2.putText(frame, f"{name} - {emotion}", (left, top - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    # Draw red box for unknown face
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                    cv2.putText(frame, "Unknown", (left, top - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Display current time and attendance info
            current_time = datetime.now().strftime('%H:%M:%S')
            cv2.putText(frame, f"Time: {current_time}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Faces detected: {len(face_locations)}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "Press 'q' to quit, 's' to save", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow('Attendance System', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.save_attendance_to_excel()
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Save attendance data before exiting
        if self.attendance_data:
            self.save_attendance_to_excel()
            print("Attendance data saved before exit.")

if __name__ == "__main__":
    # Create attendance system
    attendance_system = AttendanceSystem()
    
    # Run the system
    attendance_system.run_attendance_system()
