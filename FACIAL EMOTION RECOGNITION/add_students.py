import cv2
import os
import numpy as np

def capture_student_photo():
    """Capture a photo of a student for the attendance system"""
    print("Student Photo Capture Utility")
    print("=" * 40)
    
    # Create known_faces directory if it doesn't exist
    if not os.path.exists("known_faces"):
        os.makedirs("known_faces")
        print("Created 'known_faces' directory")
    
    # Get student name
    student_name = input("Enter student name: ").strip()
    if not student_name:
        print("Invalid name. Exiting.")
        return
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print(f"Position {student_name} in front of the camera")
    print("Press 'c' to capture photo, 'q' to quit")
    
    # Load face cascade for real-time detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces in real-time
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        # Draw rectangle around detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Display frame with face detection info
        cv2.putText(frame, f"Student: {student_name}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Faces detected: {len(faces)}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'c' to capture, 'q' to quit", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Capture Student Photo (OpenCV)', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            # Try to detect faces in the frame using OpenCV
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) == 0:
                print("No face detected. Please position the student properly.")
                continue
            elif len(faces) > 1:
                print("Multiple faces detected. Please ensure only one student is in frame.")
                continue
            
            # Save the photo
            filename = f"known_faces/{student_name}.jpg"
            cv2.imwrite(filename, frame)
            
            # Verify the saved image
            if os.path.exists(filename):
                print(f"Photo captured and saved as {filename}")
                print("Face detection working with OpenCV!")
                break
            else:
                print("Could not save photo. Please try again.")
    
    cap.release()
    cv2.destroyAllWindows()

def list_students():
    """List all students currently in the system"""
    if not os.path.exists("known_faces"):
        print("No students added yet.")
        return
    
    students = []
    for filename in os.listdir("known_faces"):
        if filename.endswith((".jpg", ".jpeg", ".png")):
            name = os.path.splitext(filename)[0]
            students.append(name)
    
    if students:
        print("Students in the system:")
        for i, student in enumerate(students, 1):
            print(f"{i}. {student}")
    else:
        print("No students found.")

def remove_student():
    """Remove a student from the system"""
    if not os.path.exists("known_faces"):
        print("No students to remove.")
        return
    
    students = []
    for filename in os.listdir("known_faces"):
        if filename.endswith((".jpg", ".jpeg", ".png")):
            name = os.path.splitext(filename)[0]
            students.append(name)
    
    if not students:
        print("No students to remove.")
        return
    
    print("Students in the system:")
    for i, student in enumerate(students, 1):
        print(f"{i}. {student}")
    
    try:
        choice = int(input("Enter the number of student to remove (or 0 to cancel): "))
        if choice == 0:
            return
        if 1 <= choice <= len(students):
            student_to_remove = students[choice - 1]
            filename = f"known_faces/{student_to_remove}.jpg"
            
            if os.path.exists(filename):
                os.remove(filename)
                print(f"Removed {student_to_remove} from the system.")
            else:
                print("File not found.")
        else:
            print("Invalid choice.")
    except ValueError:
        print("Invalid input. Please enter a number.")

def test_face_detection():
    """Test face detection functionality"""
    print("Testing face detection with webcam...")
    print("Press 'q' to quit")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    # Load face cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        # Draw rectangle around detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Display frame
        cv2.putText(frame, f"Faces detected: {len(faces)}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Face Detection Test', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def main():
    """Main menu for student management"""
    while True:
        print("\nStudent Management System (OpenCV Version)")
        print("=" * 40)
        print("1. Add new student")
        print("2. List all students")
        print("3. Remove student")
        print("4. Test face detection")
        print("5. Exit")
        
        choice = input("Enter your choice (1-5): ").strip()
        
        if choice == '1':
            capture_student_photo()
        elif choice == '2':
            list_students()
        elif choice == '3':
            remove_student()
        elif choice == '4':
            test_face_detection()
        elif choice == '5':
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
