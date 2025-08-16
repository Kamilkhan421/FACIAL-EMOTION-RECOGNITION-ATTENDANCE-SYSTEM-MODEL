import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import threading
import time
import dlib
import face_recognition
from ultralytics import YOLO
import pickle
import json

class DrowsinessDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Drowsiness Detection System")
        self.root.geometry("1600x1000")
        self.root.configure(bg='#1a1a2e')
        
        # Initialize variables
        self.video_path = None
        self.image_path = None
        self.is_video_playing = False
        self.is_camera_on = False
        self.cap = None
        self.detection_results = []
        
        # Load models
        self.face_detector = None
        self.landmark_predictor = None
        self.drowsiness_model = None
        self.age_model = None
        
        # Drowsiness detection parameters
        self.EYE_AR_THRESH = 0.21
        self.EYE_AR_CONSEC_FRAMES = 3
        self.MOUTH_AR_THRESH = 0.6
        
        # Initialize drowsiness counters
        self.drowsy_counters = {}
        self.total_drowsy_count = 0
        
        self.setup_ui()
        self.load_models()
        
    def setup_ui(self):
        """Setup the user interface"""
        # Main title
        title_frame = tk.Frame(self.root, bg='#1a1a2e')
        title_frame.pack(pady=10)
        
        title_label = tk.Label(title_frame, text="🚗 Drowsiness Detection System", 
                              font=('Arial', 28, 'bold'), fg='#00d4ff', bg='#1a1a2e')
        title_label.pack()
        
        subtitle_label = tk.Label(title_frame, text="Detect drowsy drivers and passengers with age prediction", 
                                 font=('Arial', 14), fg='#ffffff', bg='#1a1a2e')
        subtitle_label.pack()
        
        # Control panel
        control_frame = tk.Frame(self.root, bg='#16213e', relief='raised', bd=2)
        control_frame.pack(pady=10, padx=20, fill='x')
        
        # File operations
        file_frame = tk.LabelFrame(control_frame, text="File Operations", bg='#16213e', fg='#ffffff')
        file_frame.pack(side='left', padx=10, pady=10, fill='x', expand=True)
        
        tk.Button(file_frame, text="📁 Load Image", command=self.load_image, 
                  bg='#0f3460', fg='white', font=('Arial', 10, 'bold')).pack(side='left', padx=5)
        tk.Button(file_frame, text="🎥 Load Video", command=self.load_video, 
                  bg='#e94560', fg='white', font=('Arial', 10, 'bold')).pack(side='left', padx=5)
        
        # Camera operations
        camera_frame = tk.LabelFrame(control_frame, text="Camera Operations", bg='#16213e', fg='#ffffff')
        camera_frame.pack(side='left', padx=10, pady=10, fill='x', expand=True)
        
        self.camera_btn = tk.Button(camera_frame, text="📷 Start Camera", command=self.toggle_camera, 
                                   bg='#00d4ff', fg='white', font=('Arial', 10, 'bold'))
        self.camera_btn.pack(side='left', padx=5)
        
        # Detection controls
        detect_frame = tk.LabelFrame(control_frame, text="Detection", bg='#16213e', fg='#ffffff')
        detect_frame.pack(side='left', padx=10, pady=10, fill='x', expand=True)
        
        tk.Button(detect_frame, text="🔍 Detect Drowsiness", command=self.detect_drowsiness, 
                  bg='#ff6b35', fg='white', font=('Arial', 10, 'bold')).pack(side='left', padx=5)
        tk.Button(detect_frame, text="⏹️ Stop Detection", command=self.stop_detection, 
                  bg='#4a4a4a', fg='white', font=('Arial', 10, 'bold')).pack(side='left', padx=5)
        
        # Settings
        settings_frame = tk.LabelFrame(control_frame, text="Settings", bg='#16213e', fg='#ffffff')
        settings_frame.pack(side='left', padx=10, pady=10, fill='x', expand=True)
        
        tk.Button(settings_frame, text="⚙️ Configure", command=self.show_settings, 
                  bg='#7209b7', fg='white', font=('Arial', 10, 'bold')).pack(side='left', padx=5)
        
        # Main content area
        content_frame = tk.Frame(self.root, bg='#1a1a2e')
        content_frame.pack(pady=10, padx=20, fill='both', expand=True)
        
        # Left panel - Image/Video display
        self.display_frame = tk.LabelFrame(content_frame, text="Preview", bg='#16213e', fg='#ffffff')
        self.display_frame.pack(side='left', padx=10, pady=10, fill='both', expand=True)
        
        self.display_label = tk.Label(self.display_frame, text="No image/video loaded", 
                                     bg='#16213e', fg='#cccccc', font=('Arial', 16))
        self.display_label.pack(expand=True)
        
        # Right panel - Detection results and controls
        right_panel = tk.Frame(content_frame, bg='#1a1a2e')
        right_panel.pack(side='right', padx=10, pady=10, fill='both')
        
        # Detection results
        results_frame = tk.LabelFrame(right_panel, text="Detection Results", bg='#16213e', fg='#ffffff')
        results_frame.pack(fill='both', expand=True)
        
        # Results text area
        self.results_text = tk.Text(results_frame, height=15, width=45, bg='#0f3460', fg='#ffffff', 
                                   font=('Consolas', 10))
        self.results_text.pack(padx=10, pady=10, fill='both', expand=True)
        
        # Statistics panel
        stats_frame = tk.LabelFrame(right_panel, text="Statistics", bg='#16213e', fg='#ffffff')
        stats_frame.pack(fill='x', pady=(10, 0))
        
        # Stats display
        self.stats_text = tk.Text(stats_frame, height=8, width=45, bg='#0f3460', fg='#ffffff', 
                                 font=('Consolas', 9))
        self.stats_text.pack(padx=10, pady=10, fill='both', expand=True)
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        status_bar = tk.Label(self.root, textvariable=self.status_var, relief='sunken', 
                             anchor='w', bg='#16213e', fg='#ffffff')
        status_bar.pack(side='bottom', fill='x')
        
    def load_models(self):
        """Load all required models"""
        try:
            self.status_var.set("Loading models...")
            self.root.update()
            
            # Load face detection models
            self.face_detector = dlib.get_frontal_face_detector()
            self.landmark_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
            
            # Load drowsiness detection model
            if os.path.exists("drowsiness_model.pkl"):
                with open("drowsiness_model.pkl", 'rb') as f:
                    self.drowsiness_model = pickle.load(f)
            
            # Load age prediction model
            if os.path.exists("age_model.pkl"):
                with open("age_model.pkl", 'rb') as f:
                    self.age_model = pickle.load(f)
            
            # Load YOLO for person detection
            self.yolo_model = YOLO('yolov8n.pt')
            
            self.status_var.set("Models loaded successfully")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load models: {str(e)}")
            self.status_var.set("Model loading failed")
    
    def load_image(self):
        """Load an image file"""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )
        
        if file_path:
            self.image_path = file_path
            self.video_path = None
            self.display_image(file_path)
            self.status_var.set(f"Image loaded: {os.path.basename(file_path)}")
    
    def load_video(self):
        """Load a video file"""
        file_path = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv")]
        )
        
        if file_path:
            self.video_path = file_path
            self.image_path = None
            self.display_video_thumbnail(file_path)
            self.status_var.set(f"Video loaded: {os.path.basename(file_path)}")
    
    def display_image(self, image_path):
        """Display an image in the GUI"""
        try:
            image = Image.open(image_path)
            # Resize image to fit display
            display_size = (700, 500)
            image.thumbnail(display_size, Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image)
            
            self.display_label.configure(image=photo, text="")
            self.display_label.image = photo
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display image: {str(e)}")
    
    def display_video_thumbnail(self, video_path):
        """Display first frame of video as thumbnail"""
        try:
            cap = cv2.VideoCapture(video_path)
            ret, frame = cap.read()
            cap.release()
            
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame_rgb)
                display_size = (700, 500)
                image.thumbnail(display_size, Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(image)
                
                self.display_label.configure(image=photo, text="")
                self.display_label.image = photo
                
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display video thumbnail: {str(e)}")
    
    def toggle_camera(self):
        """Toggle camera on/off"""
        if not self.is_camera_on:
            self.start_camera()
        else:
            self.stop_camera()
    
    def start_camera(self):
        """Start live camera feed"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not open camera")
                return
            
            self.is_camera_on = True
            self.camera_btn.configure(text="📷 Stop Camera", bg='#e94560')
            self.status_var.set("Camera started")
            
            # Start camera thread
            self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
            self.camera_thread.start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start camera: {str(e)}")
    
    def stop_camera(self):
        """Stop live camera feed"""
        self.is_camera_on = False
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.camera_btn.configure(text="📷 Start Camera", bg='#00d4ff')
        self.status_var.set("Camera stopped")
        
        # Clear display
        self.display_label.configure(image="", text="Camera stopped")
    
    def camera_loop(self):
        """Camera feed loop"""
        while self.is_camera_on:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    # Resize frame for display
                    frame_resized = cv2.resize(frame, (700, 500))
                    frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                    image = Image.fromarray(frame_rgb)
                    photo = ImageTk.PhotoImage(image)
                    
                    # Update display in main thread
                    self.root.after(0, self.update_camera_display, photo)
            
            time.sleep(0.03)  # ~30 FPS
    
    def update_camera_display(self, photo):
        """Update camera display in main thread"""
        if self.is_camera_on:
            self.display_label.configure(image=photo, text="")
            self.display_label.image = photo
    
    def detect_drowsiness(self):
        """Detect drowsiness in current image/video/camera"""
        if not self.face_detector or not self.landmark_predictor:
            messagebox.showerror("Error", "Models not loaded")
            return
        
        if self.image_path:
            self.detect_in_image()
        elif self.video_path:
            self.detect_in_video()
        elif self.is_camera_on:
            self.detect_in_camera()
        else:
            messagebox.showwarning("Warning", "Please load an image/video or start camera first")
    
    def detect_in_image(self):
        """Detect drowsiness in loaded image"""
        try:
            self.status_var.set("Detecting drowsiness in image...")
            self.root.update()
            
            # Load and process image
            image = cv2.imread(self.image_path)
            results = self.process_frame(image)
            
            # Display results
            self.display_detection_results(results)
            self.update_statistics(results)
            
            # Show drowsiness alert if needed
            if results['drowsy_count'] > 0:
                self.show_drowsiness_alert(results)
            
            self.status_var.set(f"Detection complete: {results['total_people']} people, {results['drowsy_count']} drowsy")
            
        except Exception as e:
            messagebox.showerror("Error", f"Detection failed: {str(e)}")
            self.status_var.set("Detection failed")
    
    def detect_in_video(self):
        """Detect drowsiness in loaded video"""
        try:
            self.status_var.set("Detecting drowsiness in video...")
            self.root.update()
            
            # Process video frame by frame
            cap = cv2.VideoCapture(self.video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            frame_count = 0
            drowsy_frames = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                if frame_count % 30 == 0:  # Process every 30th frame for speed
                    results = self.process_frame(frame)
                    if results['drowsy_count'] > 0:
                        drowsy_frames += 1
                
                # Update progress
                if frame_count % 100 == 0:
                    progress = (frame_count / total_frames) * 100
                    self.status_var.set(f"Processing video: {progress:.1f}%")
                    self.root.update()
            
            cap.release()
            
            # Calculate video statistics
            video_results = {
                'total_people': max([self.process_frame(cv2.imread(self.video_path))['total_people']]),
                'drowsy_count': drowsy_frames,
                'drowsy_percentage': (drowsy_frames / (total_frames / 30)) * 100 if total_frames > 0 else 0,
                'video_duration': total_frames / fps if fps > 0 else 0
            }
            
            self.display_detection_results(video_results)
            self.update_statistics(video_results)
            
            if video_results['drowsy_count'] > 0:
                self.show_drowsiness_alert(video_results)
            
            self.status_var.set(f"Video analysis complete: {video_results['drowsy_count']} drowsy frames detected")
            
        except Exception as e:
            messagebox.showerror("Error", f"Video detection failed: {str(e)}")
            self.status_var.set("Video detection failed")
    
    def detect_in_camera(self):
        """Detect drowsiness in live camera feed"""
        if not self.is_camera_on:
            return
        
        try:
            # Capture current frame
            ret, frame = self.cap.read()
            if ret:
                # Process frame
                results = self.process_frame(frame)
                
                # Display results
                self.display_detection_results(results)
                self.update_statistics(results)
                
                # Show alert if drowsy people detected
                if results['drowsy_count'] > 0:
                    self.show_drowsiness_alert(results)
                
        except Exception as e:
            print(f"Camera detection error: {e}")
    
    def process_frame(self, frame):
        """Process a single frame for drowsiness detection"""
        try:
            # Convert to RGB for face detection
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            faces = self.face_detector(rgb_frame)
            
            results = {
                'total_people': len(faces),
                'drowsy_count': 0,
                'drowsy_details': [],
                'people_details': []
            }
            
            for i, face in enumerate(faces):
                # Get facial landmarks
                landmarks = self.landmark_predictor(rgb_frame, face)
                landmarks = self.shape_to_np(landmarks)
                
                # Calculate eye aspect ratio
                left_eye = self.get_eye_aspect_ratio(landmarks, 'left')
                right_eye = self.get_eye_aspect_ratio(landmarks, 'right')
                eye_ar = (left_eye + right_eye) / 2.0
                
                # Calculate mouth aspect ratio
                mouth_ar = self.get_mouth_aspect_ratio(landmarks)
                
                # Determine drowsiness
                is_drowsy = self.is_drowsy(eye_ar, mouth_ar)
                
                # Predict age if drowsy
                age = None
                if is_drowsy and self.age_model:
                    age = self.predict_age(frame, face)
                
                # Get face location for drawing
                x, y, w, h = face.left(), face.top(), face.width(), face.height()
                
                person_info = {
                    'id': i,
                    'location': (x, y, w, h),
                    'eye_ar': eye_ar,
                    'mouth_ar': mouth_ar,
                    'is_drowsy': is_drowsy,
                    'age': age
                }
                
                results['people_details'].append(person_info)
                
                if is_drowsy:
                    results['drowsy_count'] += 1
                    results['drowsy_details'].append(person_info)
                
                # Draw bounding box
                color = (0, 0, 255) if is_drowsy else (0, 255, 0)  # Red for drowsy, green for awake
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                
                # Add label
                label = f"Person {i+1}"
                if is_drowsy:
                    label += f" (Drowsy, Age: {age if age else 'Unknown'})"
                else:
                    label += " (Awake)"
                
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            return results
            
        except Exception as e:
            print(f"Frame processing error: {e}")
            return {'total_people': 0, 'drowsy_count': 0, 'drowsy_details': [], 'people_details': []}
    
    def shape_to_np(self, shape):
        """Convert dlib shape to numpy array"""
        coords = np.zeros((68, 2), dtype=int)
        for i in range(68):
            coords[i] = (shape.part(i).x, shape.part(i).y)
        return coords
    
    def get_eye_aspect_ratio(self, landmarks, eye):
        """Calculate eye aspect ratio"""
        if eye == 'left':
            points = landmarks[36:42]  # Left eye points
        else:
            points = landmarks[42:48]  # Right eye points
        
        # Calculate vertical distances
        A = np.linalg.norm(points[1] - points[5])
        B = np.linalg.norm(points[2] - points[4])
        
        # Calculate horizontal distance
        C = np.linalg.norm(points[0] - points[3])
        
        # Calculate eye aspect ratio
        ear = (A + B) / (2.0 * C)
        return ear
    
    def get_mouth_aspect_ratio(self, landmarks):
        """Calculate mouth aspect ratio"""
        # Mouth points (48-68)
        points = landmarks[48:68]
        
        # Calculate vertical distances
        A = np.linalg.norm(points[2] - points[6])
        B = np.linalg.norm(points[3] - points[5])
        
        # Calculate horizontal distance
        C = np.linalg.norm(points[0] - points[4])
        
        # Calculate mouth aspect ratio
        mar = (A + B) / (2.0 * C)
        return mar
    
    def is_drowsy(self, eye_ar, mouth_ar):
        """Determine if person is drowsy based on eye and mouth ratios"""
        # Check if eyes are closed
        eyes_closed = eye_ar < self.EYE_AR_THRESH
        
        # Check if mouth is open (yawning)
        mouth_open = mouth_ar > self.MOUTH_AR_THRESH
        
        # Person is drowsy if eyes are closed or mouth is open (yawning)
        return eyes_closed or mouth_open
    
    def predict_age(self, frame, face):
        """Predict age of the person"""
        try:
            if not self.age_model:
                return None
            
            # Extract face region
            x, y, w, h = face.left(), face.top(), face.width(), face.height()
            face_roi = frame[y:y+h, x:x+w]
            
            if face_roi.size == 0:
                return None
            
            # Resize for model input
            face_resized = cv2.resize(face_roi, (64, 64))
            face_normalized = face_resized.astype('float32') / 255.0
            face_input = np.expand_dims(face_normalized, axis=0)
            
            # Predict age
            age_prediction = self.age_model.predict(face_input)
            predicted_age = int(age_prediction[0])
            
            return predicted_age
            
        except Exception as e:
            print(f"Age prediction error: {e}")
            return None
    
    def display_detection_results(self, results):
        """Display detection results in the results panel"""
        self.results_text.delete(1.0, tk.END)
        
        if results['total_people'] == 0:
            self.results_text.insert(tk.END, "No people detected in the frame")
            return
        
        self.results_text.insert(tk.END, f"🚗 DROWSINESS DETECTION RESULTS\n")
        self.results_text.insert(tk.END, f"{'='*50}\n\n")
        
        # Overall summary
        self.results_text.insert(tk.END, f"📊 SUMMARY:\n")
        self.results_text.insert(tk.END, f"Total People: {results['total_people']}\n")
        self.results_text.insert(tk.END, f"Drowsy People: {results['drowsy_count']}\n")
        self.results_text.insert(tk.END, f"Awake People: {results['total_people'] - results['drowsy_count']}\n\n")
        
        # Individual details
        if results['people_details']:
            self.results_text.insert(tk.END, f"👥 INDIVIDUAL DETAILS:\n")
            self.results_text.insert(tk.END, f"{'='*50}\n")
            
            for person in results['people_details']:
                status = "🔴 DROWSY" if person['is_drowsy'] else "🟢 AWAKE"
                age_info = f", Age: {person['age']}" if person['age'] else ""
                
                self.results_text.insert(tk.END, 
                    f"Person {person['id']+1}: {status}{age_info}\n")
                self.results_text.insert(tk.END, 
                    f"  Eye AR: {person['eye_ar']:.3f}, Mouth AR: {person['mouth_ar']:.3f}\n\n")
        
        # Drowsy people details
        if results['drowsy_details']:
            self.results_text.insert(tk.END, f"⚠️ DROWSY PEOPLE DETAILS:\n")
            self.results_text.insert(tk.END, f"{'='*50}\n")
            
            for drowsy_person in results['drowsy_details']:
                age_info = f"Age: {drowsy_person['age']}" if drowsy_person['age'] else "Age: Unknown"
                self.results_text.insert(tk.END, 
                    f"Person {drowsy_person['id']+1}: {age_info}\n")
                self.results_text.insert(tk.END, 
                    f"  Location: {drowsy_person['location']}\n")
                self.results_text.insert(tk.END, 
                    f"  Eye AR: {drowsy_person['eye_ar']:.3f}\n")
                self.results_text.insert(tk.END, 
                    f"  Mouth AR: {drowsy_person['mouth_ar']:.3f}\n\n")
    
    def update_statistics(self, results):
        """Update statistics display"""
        self.stats_text.delete(1.0, tk.END)
        
        self.stats_text.insert(tk.END, f"📈 REAL-TIME STATISTICS\n")
        self.stats_text.insert(tk.END, f"{'='*30}\n\n")
        
        # Current frame stats
        self.stats_text.insert(tk.END, f"Current Frame:\n")
        self.stats_text.insert(tk.END, f"  People: {results['total_people']}\n")
        self.stats_text.insert(tk.END, f"  Drowsy: {results['drowsy_count']}\n")
        self.stats_text.insert(tk.END, f"  Awake: {results['total_people'] - results['drowsy_count']}\n\n")
        
        # Calculate drowsiness percentage
        if results['total_people'] > 0:
            drowsy_percentage = (results['drowsy_count'] / results['total_people']) * 100
            self.stats_text.insert(tk.END, f"Drowsiness Rate: {drowsy_percentage:.1f}%\n\n")
        
        # Safety recommendations
        if results['drowsy_count'] > 0:
            self.stats_text.insert(tk.END, f"⚠️ SAFETY ALERT:\n")
            self.stats_text.insert(tk.END, f"  {results['drowsy_count']} person(s) detected as drowsy\n")
            self.stats_text.insert(tk.END, f"  Consider taking a break\n")
            self.stats_text.insert(tk.END, f"  Pull over if driving\n")
        else:
            self.stats_text.insert(tk.END, f"✅ SAFETY STATUS:\n")
            self.stats_text.insert(tk.END, f"  All people are awake\n")
            self.stats_text.insert(tk.END, f"  Safe to continue\n")
    
    def show_drowsiness_alert(self, results):
        """Show pop-up alert for drowsy people"""
        if results['drowsy_count'] == 0:
            return
        
        # Prepare alert message
        alert_title = "⚠️ DROWSINESS DETECTED!"
        
        if results['drowsy_count'] == 1:
            person = results['drowsy_details'][0]
            age_info = f"Age: {person['age']}" if person['age'] else "Age: Unknown"
            alert_message = f"WARNING: 1 person detected as drowsy!\n\n{age_info}\n\n"
        else:
            alert_message = f"WARNING: {results['drowsy_count']} people detected as drowsy!\n\n"
            for i, person in enumerate(results['drowsy_details']):
                age_info = f"Age: {person['age']}" if person['age'] else "Age: Unknown"
                alert_message += f"Person {i+1}: {age_info}\n"
            alert_message += "\n"
        
        alert_message += "SAFETY RECOMMENDATIONS:\n"
        alert_message += "• Take a break immediately\n"
        alert_message += "• Pull over if driving\n"
        alert_message += "• Get some rest\n"
        alert_message += "• Consider switching drivers"
        
        messagebox.showwarning(alert_title, alert_message)
    
    def show_settings(self):
        """Show settings configuration dialog"""
        settings_window = tk.Toplevel(self.root)
        settings_window.title("Settings")
        settings_window.geometry("400x300")
        settings_window.configure(bg='#16213e')
        
        # Settings content
        tk.Label(settings_window, text="Drowsiness Detection Settings", 
                font=('Arial', 16, 'bold'), bg='#16213e', fg='#ffffff').pack(pady=10)
        
        # Eye aspect ratio threshold
        tk.Label(settings_window, text="Eye AR Threshold:", bg='#16213e', fg='#ffffff').pack()
        eye_threshold = tk.Scale(settings_window, from_=0.1, to=0.4, resolution=0.01, 
                                orient='horizontal', bg='#16213e', fg='#ffffff')
        eye_threshold.set(self.EYE_AR_THRESH)
        eye_threshold.pack()
        
        # Mouth aspect ratio threshold
        tk.Label(settings_window, text="Mouth AR Threshold:", bg='#16213e', fg='#ffffff').pack()
        mouth_threshold = tk.Scale(settings_window, from_=0.3, to=1.0, resolution=0.1, 
                                  orient='horizontal', bg='#16213e', fg='#ffffff')
        mouth_threshold.set(self.MOUTH_AR_THRESH)
        mouth_threshold.pack()
        
        # Save button
        def save_settings():
            self.EYE_AR_THRESH = eye_threshold.get()
            self.MOUTH_AR_THRESH = mouth_threshold.get()
            settings_window.destroy()
            messagebox.showinfo("Success", "Settings saved successfully!")
        
        tk.Button(settings_window, text="Save Settings", command=save_settings, 
                  bg='#00d4ff', fg='white', font=('Arial', 10, 'bold')).pack(pady=20)
    
    def stop_detection(self):
        """Stop ongoing detection"""
        self.status_var.set("Detection stopped")
    
    def on_closing(self):
        """Cleanup when closing the application"""
        if self.cap:
            self.cap.release()
        self.root.destroy()

def main():
    root = tk.Tk()
    app = DrowsinessDetectionGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()
