import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import threading
import time
from ultralytics import YOLO
import json

class AnimalDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Animal Detection System")
        self.root.geometry("1400x900")
        self.root.configure(bg='#2c3e50')
        
        # Initialize variables
        self.video_path = None
        self.image_path = None
        self.is_video_playing = False
        self.is_camera_on = False
        self.cap = None
        self.model = None
        self.detection_results = []
        
        # Animal classification data
        self.animal_classes = {
            'carnivorous': ['lion', 'tiger', 'wolf', 'bear', 'shark', 'crocodile', 'eagle', 'hawk', 'snake', 'spider'],
            'herbivorous': ['deer', 'elephant', 'giraffe', 'zebra', 'cow', 'horse', 'sheep', 'goat', 'rabbit', 'squirrel'],
            'omnivorous': ['pig', 'raccoon', 'bear', 'fox', 'crow', 'seagull', 'duck', 'chicken']
        }
        
        self.setup_ui()
        self.load_model()
        
    def setup_ui(self):
        """Setup the user interface"""
        # Main title
        title_frame = tk.Frame(self.root, bg='#2c3e50')
        title_frame.pack(pady=10)
        
        title_label = tk.Label(title_frame, text="🦁 Animal Detection System", 
                              font=('Arial', 24, 'bold'), fg='#ecf0f1', bg='#2c3e50')
        title_label.pack()
        
        subtitle_label = tk.Label(title_frame, text="Detect and classify animals with carnivorous highlighting", 
                                 font=('Arial', 12), fg='#bdc3c7', bg='#2c3e50')
        subtitle_label.pack()
        
        # Control panel
        control_frame = tk.Frame(self.root, bg='#34495e', relief='raised', bd=2)
        control_frame.pack(pady=10, padx=20, fill='x')
        
        # File operations
        file_frame = tk.LabelFrame(control_frame, text="File Operations", bg='#34495e', fg='#ecf0f1')
        file_frame.pack(side='left', padx=10, pady=10, fill='x', expand=True)
        
        tk.Button(file_frame, text="📁 Load Image", command=self.load_image, 
                  bg='#3498db', fg='white', font=('Arial', 10, 'bold')).pack(side='left', padx=5)
        tk.Button(file_frame, text="🎥 Load Video", command=self.load_video, 
                  bg='#e74c3c', fg='white', font=('Arial', 10, 'bold')).pack(side='left', padx=5)
        
        # Camera operations
        camera_frame = tk.LabelFrame(control_frame, text="Camera Operations", bg='#34495e', fg='#ecf0f1')
        camera_frame.pack(side='left', padx=10, pady=10, fill='x', expand=True)
        
        self.camera_btn = tk.Button(camera_frame, text="📷 Start Camera", command=self.toggle_camera, 
                                   bg='#27ae60', fg='white', font=('Arial', 10, 'bold'))
        self.camera_btn.pack(side='left', padx=5)
        
        # Detection controls
        detect_frame = tk.LabelFrame(control_frame, text="Detection", bg='#34495e', fg='#ecf0f1')
        detect_frame.pack(side='left', padx=10, pady=10, fill='x', expand=True)
        
        tk.Button(detect_frame, text="🔍 Detect Animals", command=self.detect_animals, 
                  bg='#f39c12', fg='white', font=('Arial', 10, 'bold')).pack(side='left', padx=5)
        tk.Button(detect_frame, text="⏹️ Stop Detection", command=self.stop_detection, 
                  bg='#95a5a6', fg='white', font=('Arial', 10, 'bold')).pack(side='left', padx=5)
        
        # Main content area
        content_frame = tk.Frame(self.root, bg='#2c3e50')
        content_frame.pack(pady=10, padx=20, fill='both', expand=True)
        
        # Left panel - Image/Video display
        self.display_frame = tk.LabelFrame(content_frame, text="Preview", bg='#34495e', fg='#ecf0f1')
        self.display_frame.pack(side='left', padx=10, pady=10, fill='both', expand=True)
        
        self.display_label = tk.Label(self.display_frame, text="No image/video loaded", 
                                     bg='#34495e', fg='#bdc3c7', font=('Arial', 14))
        self.display_label.pack(expand=True)
        
        # Right panel - Detection results
        results_frame = tk.LabelFrame(content_frame, text="Detection Results", bg='#34495e', fg='#ecf0f1')
        results_frame.pack(side='right', padx=10, pady=10, fill='both')
        
        # Results text area
        self.results_text = tk.Text(results_frame, height=20, width=40, bg='#2c3e50', fg='#ecf0f1', 
                                   font=('Consolas', 10))
        self.results_text.pack(padx=10, pady=10, fill='both', expand=True)
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        status_bar = tk.Label(self.root, textvariable=self.status_var, relief='sunken', 
                             anchor='w', bg='#34495e', fg='#ecf0f1')
        status_bar.pack(side='bottom', fill='x')
        
    def load_model(self):
        """Load the YOLO model for animal detection"""
        try:
            self.status_var.set("Loading YOLO model...")
            self.root.update()
            
            # Try to load custom trained model first
            if os.path.exists("animal_detection_model.pt"):
                self.model = YOLO("animal_detection_model.pt")
                self.status_var.set("Custom model loaded successfully")
            else:
                # Load pre-trained YOLO model and fine-tune for animals
                self.model = YOLO("yolov8n.pt")
                self.status_var.set("Pre-trained YOLO model loaded")
                
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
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
            display_size = (600, 400)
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
                display_size = (600, 400)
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
            self.camera_btn.configure(text="📷 Stop Camera", bg='#e74c3c')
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
        
        self.camera_btn.configure(text="📷 Start Camera", bg='#27ae60')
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
                    frame_resized = cv2.resize(frame, (600, 400))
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
    
    def detect_animals(self):
        """Detect animals in current image/video/camera"""
        if not self.model:
            messagebox.showerror("Error", "Model not loaded")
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
        """Detect animals in loaded image"""
        try:
            self.status_var.set("Detecting animals in image...")
            self.root.update()
            
            # Run detection
            results = self.model(self.image_path)
            
            # Process results
            self.process_detection_results(results, self.image_path)
            
        except Exception as e:
            messagebox.showerror("Error", f"Detection failed: {str(e)}")
            self.status_var.set("Detection failed")
    
    def detect_in_video(self):
        """Detect animals in loaded video"""
        try:
            self.status_var.set("Detecting animals in video...")
            self.root.update()
            
            # Run detection on video
            results = self.model(self.video_path, save=True)
            
            # Process results
            self.process_detection_results(results, self.video_path)
            
        except Exception as e:
            messagebox.showerror("Error", f"Video detection failed: {str(e)}")
            self.status_var.set("Video detection failed")
    
    def detect_in_camera(self):
        """Detect animals in live camera feed"""
        if not self.is_camera_on:
            return
        
        try:
            # Capture current frame
            ret, frame = self.cap.read()
            if ret:
                # Run detection
                results = self.model(frame)
                
                # Process results
                self.process_detection_results(results, frame)
                
        except Exception as e:
            print(f"Camera detection error: {e}")
    
    def process_detection_results(self, results, source):
        """Process and display detection results"""
        try:
            self.detection_results = []
            carnivorous_count = 0
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get detection info
                        coords = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        class_name = result.names[class_id]
                        
                        # Check if it's an animal (you can customize this list)
                        if self.is_animal(class_name):
                            # Determine if carnivorous
                            is_carnivorous = self.is_carnivorous(class_name)
                            if is_carnivorous:
                                carnivorous_count += 1
                            
                            detection_info = {
                                'class': class_name,
                                'confidence': confidence,
                                'coords': coords,
                                'carnivorous': is_carnivorous
                            }
                            self.detection_results.append(detection_info)
            
            # Display results
            self.display_detection_results()
            
            # Show carnivorous alert
            if carnivorous_count > 0:
                self.show_carnivorous_alert(carnivorous_count)
            
            self.status_var.set(f"Detection complete: {len(self.detection_results)} animals found")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to process results: {str(e)}")
    
    def is_animal(self, class_name):
        """Check if detected object is an animal"""
        animal_keywords = ['animal', 'mammal', 'bird', 'fish', 'reptile', 'amphibian']
        return any(keyword in class_name.lower() for keyword in animal_keywords)
    
    def is_carnivorous(self, class_name):
        """Check if animal is carnivorous"""
        return class_name.lower() in [animal.lower() for animal in self.animal_classes['carnivorous']]
    
    def display_detection_results(self):
        """Display detection results in the results panel"""
        self.results_text.delete(1.0, tk.END)
        
        if not self.detection_results:
            self.results_text.insert(tk.END, "No animals detected")
            return
        
        # Group by carnivorous status
        carnivorous = [d for d in self.detection_results if d['carnivorous']]
        herbivorous = [d for d in self.detection_results if not d['carnivorous']]
        
        self.results_text.insert(tk.END, f"🦁 ANIMAL DETECTION RESULTS\n")
        self.results_text.insert(tk.END, f"{'='*50}\n\n")
        
        if carnivorous:
            self.results_text.insert(tk.END, f"🔴 CARNIVOROUS ANIMALS ({len(carnivorous)}):\n")
            for i, det in enumerate(carnivorous, 1):
                self.results_text.insert(tk.END, 
                    f"{i}. {det['class'].title()} (Confidence: {det['confidence']:.2f})\n")
            self.results_text.insert(tk.END, "\n")
        
        if herbivorous:
            self.results_text.insert(tk.END, f"🟢 OTHER ANIMALS ({len(herbivorous)}):\n")
            for i, det in enumerate(herbivorous, 1):
                self.results_text.insert(tk.END, 
                    f"{i}. {det['class'].title()} (Confidence: {det['confidence']:.2f})\n")
        
        # Add summary
        self.results_text.insert(tk.END, f"\n{'='*50}\n")
        self.results_text.insert(tk.END, f"Total Animals: {len(self.detection_results)}\n")
        self.results_text.insert(tk.END, f"Carnivorous: {len(carnivorous)}\n")
        self.results_text.insert(tk.END, f"Others: {len(herbivorous)}\n")
    
    def show_carnivorous_alert(self, count):
        """Show pop-up alert for carnivorous animals"""
        messagebox.showwarning(
            "⚠️ CARNIVOROUS ANIMALS DETECTED!",
            f"WARNING: {count} carnivorous animal(s) detected!\n\n"
            "These animals are highlighted in RED in the detection results.\n"
            "Please exercise caution and maintain safe distance."
        )
    
    def stop_detection(self):
        """Stop ongoing detection"""
        self.status_var.set("Detection stopped")
        # Additional cleanup if needed
    
    def on_closing(self):
        """Cleanup when closing the application"""
        if self.cap:
            self.cap.release()
        self.root.destroy()

def main():
    root = tk.Tk()
    app = AnimalDetectionGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()
