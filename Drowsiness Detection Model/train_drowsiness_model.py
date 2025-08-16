import os
import cv2
import numpy as np
import dlib
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import random

class DrowsinessModelTrainer:
    def __init__(self):
        self.dataset_path = "drowsiness_dataset"
        self.face_detector = dlib.get_frontal_face_detector()
        self.landmark_predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
        
        # Create dataset structure
        self.create_dataset_structure()
        
        # Initialize models
        self.drowsiness_model = None
        self.age_model = None
        
    def create_dataset_structure(self):
        """Create the dataset directory structure"""
        directories = [
            self.dataset_path,
            os.path.join(self.dataset_path, "awake"),
            os.path.join(self.dataset_path, "drowsy"),
            os.path.join(self.dataset_path, "age_data")
        ]
        
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory)
        
        print("✅ Dataset directory structure created")
    
    def generate_synthetic_data(self, num_samples=500):
        """Generate synthetic drowsiness detection data"""
        print("🔄 Generating synthetic training data...")
        
        # Create synthetic faces with different eye/mouth states
        for i in range(num_samples):
            # Create random face image
            face_img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
            
            # Add synthetic facial features
            if i < num_samples // 2:
                # Awake faces - open eyes, closed mouth
                cv2.circle(face_img, (40, 40), 8, (255, 255, 255), -1)  # Left eye
                cv2.circle(face_img, (88, 40), 8, (255, 255, 255), -1)  # Right eye
                cv2.ellipse(face_img, (64, 80), (20, 5), 0, 0, 180, (255, 255, 255), -1)  # Closed mouth
                label = "awake"
            else:
                # Drowsy faces - closed eyes, open mouth
                cv2.ellipse(face_img, (40, 40), (8, 2), 0, 0, 180, (255, 255, 255), -1)  # Closed left eye
                cv2.ellipse(face_img, (88, 40), (8, 2), 0, 0, 180, (255, 255, 255), -1)  # Closed right eye
                cv2.circle(face_img, (64, 80), 15, (255, 255, 255), -1)  # Open mouth
                label = "drowsy"
            
            # Save image
            img_path = os.path.join(self.dataset_path, label, f"face_{i:04d}.jpg")
            cv2.imwrite(img_path, face_img)
            
            # Create corresponding label file
            label_path = os.path.join(self.dataset_path, label, f"face_{i:04d}.txt")
            with open(label_path, 'w') as f:
                f.write(label)
        
        print(f"✅ Generated {num_samples} synthetic training samples")
    
    def extract_facial_features(self, image_path):
        """Extract facial features from an image"""
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                return None
            
            # Convert to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            faces = self.face_detector(rgb_image)
            if len(faces) == 0:
                return None
            
            # Use first face
            face = faces[0]
            
            # Get facial landmarks
            landmarks = self.landmark_predictor(rgb_image, face)
            landmarks = self.shape_to_np(landmarks)
            
            # Calculate features
            features = []
            
            # Eye aspect ratios
            left_eye_ar = self.get_eye_aspect_ratio(landmarks, 'left')
            right_eye_ar = self.get_eye_aspect_ratio(landmarks, 'right')
            features.extend([left_eye_ar, right_eye_ar])
            
            # Mouth aspect ratio
            mouth_ar = self.get_mouth_aspect_ratio(landmarks)
            features.append(mouth_ar)
            
            # Additional geometric features
            # Face width/height ratio
            face_width = face.width()
            face_height = face.height()
            face_ratio = face_width / face_height if face_height > 0 else 1.0
            features.append(face_ratio)
            
            # Eye distances
            left_eye_center = np.mean(landmarks[36:42], axis=0)
            right_eye_center = np.mean(landmarks[42:48], axis=0)
            eye_distance = np.linalg.norm(left_eye_center - right_eye_center)
            features.append(eye_distance)
            
            # Nose position
            nose_tip = landmarks[30]
            nose_y = nose_tip[1]
            features.append(nose_y)
            
            return features
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return None
    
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
        ear = (A + B) / (2.0 * C) if C > 0 else 0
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
        mar = (A + B) / (2.0 * C) if C > 0 else 0
        return mar
    
    def prepare_drowsiness_dataset(self):
        """Prepare dataset for drowsiness detection"""
        print("🔄 Preparing drowsiness detection dataset...")
        
        features_list = []
        labels_list = []
        
        # Process awake images
        awake_dir = os.path.join(self.dataset_path, "awake")
        for filename in os.listdir(awake_dir):
            if filename.endswith('.jpg'):
                img_path = os.path.join(awake_dir, filename)
                features = self.extract_facial_features(img_path)
                
                if features:
                    features_list.append(features)
                    labels_list.append(0)  # 0 for awake
        
        # Process drowsy images
        drowsy_dir = os.path.join(self.dataset_path, "drowsy")
        for filename in os.listdir(drowsy_dir):
            if filename.endswith('.jpg'):
                img_path = os.path.join(drowsy_dir, filename)
                features = self.extract_facial_features(img_path)
                
                if features:
                    features_list.append(features)
                    labels_list.append(1)  # 1 for drowsy
        
        if not features_list:
            print("❌ No features extracted. Please check your dataset.")
            return None, None
        
        # Convert to numpy arrays
        X = np.array(features_list)
        y = np.array(labels_list)
        
        print(f"✅ Dataset prepared: {len(X)} samples, {len(np.unique(y))} classes")
        return X, y
    
    def train_drowsiness_model(self):
        """Train the drowsiness detection model"""
        print("🚀 Training drowsiness detection model...")
        
        # Prepare dataset
        X, y = self.prepare_drowsiness_dataset()
        if X is None:
            return False
        
        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Initialize and train model
        self.drowsiness_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.drowsiness_model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.drowsiness_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"✅ Drowsiness model trained successfully!")
        print(f"📊 Accuracy: {accuracy:.4f}")
        print(f"📊 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Awake', 'Drowsy']))
        
        # Save model
        with open("drowsiness_model.pkl", 'wb') as f:
            pickle.dump(self.drowsiness_model, f)
        
        print("✅ Model saved as drowsiness_model.pkl")
        return True
    
    def generate_age_data(self, num_samples=300):
        """Generate synthetic age prediction data"""
        print("🔄 Generating synthetic age prediction data...")
        
        age_ranges = [
            (18, 25, "young"),
            (26, 40, "adult"),
            (41, 60, "middle"),
            (61, 80, "senior")
        ]
        
        for age_min, age_max, category in age_ranges:
            category_dir = os.path.join(self.dataset_path, "age_data", category)
            if not os.path.exists(category_dir):
                os.makedirs(category_dir)
            
            samples_per_category = num_samples // len(age_ranges)
            
            for i in range(samples_per_category):
                # Create synthetic face with age characteristics
                face_img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
                
                # Add age-specific features
                if category == "young":
                    # Smooth skin, bright colors
                    face_img = cv2.add(face_img, np.random.randint(20, 50, (64, 64, 3)))
                elif category == "adult":
                    # Medium features
                    face_img = cv2.add(face_img, np.random.randint(10, 30, (64, 64, 3)))
                elif category == "middle":
                    # Some texture, darker
                    face_img = cv2.add(face_img, np.random.randint(-10, 20, (64, 64, 3)))
                else:  # senior
                    # More texture, wrinkles simulation
                    face_img = cv2.add(face_img, np.random.randint(-30, 10, (64, 64, 3)))
                
                # Save image
                img_path = os.path.join(category_dir, f"age_{category}_{i:04d}.jpg")
                cv2.imwrite(img_path, face_img)
                
                # Create age label file
                age = random.randint(age_min, age_max)
                label_path = os.path.join(category_dir, f"age_{category}_{i:04d}.txt")
                with open(label_path, 'w') as f:
                    f.write(str(age))
        
        print(f"✅ Generated {num_samples} synthetic age prediction samples")
    
    def prepare_age_dataset(self):
        """Prepare dataset for age prediction"""
        print("🔄 Preparing age prediction dataset...")
        
        features_list = []
        ages_list = []
        
        age_data_dir = os.path.join(self.dataset_path, "age_data")
        
        for category in os.listdir(age_data_dir):
            category_dir = os.path.join(age_data_dir, category)
            if not os.path.isdir(category_dir):
                continue
            
            for filename in os.listdir(category_dir):
                if filename.endswith('.jpg'):
                    img_path = os.path.join(category_dir, filename)
                    label_path = os.path.join(category_dir, filename.replace('.jpg', '.txt'))
                    
                    # Load image and extract features
                    image = cv2.imread(img_path)
                    if image is not None:
                        # Resize and normalize
                        image_resized = cv2.resize(image, (64, 64))
                        image_normalized = image_resized.astype('float32') / 255.0
                        
                        # Flatten image
                        features = image_normalized.flatten()
                        
                        # Load age label
                        if os.path.exists(label_path):
                            with open(label_path, 'r') as f:
                                age = int(f.read().strip())
                            
                            features_list.append(features)
                            ages_list.append(age)
        
        if not features_list:
            print("❌ No age data prepared. Please check your dataset.")
            return None, None
        
        # Convert to numpy arrays
        X = np.array(features_list)
        y = np.array(ages_list)
        
        print(f"✅ Age dataset prepared: {len(X)} samples, age range: {y.min()}-{y.max()}")
        return X, y
    
    def train_age_model(self):
        """Train the age prediction model"""
        print("🚀 Training age prediction model...")
        
        # Prepare dataset
        X, y = self.prepare_age_dataset()
        if X is None:
            return False
        
        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Initialize and train model
        self.age_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.age_model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.age_model.predict(X_test)
        
        # Calculate metrics
        mae = np.mean(np.abs(y_test - y_pred))
        rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
        
        print(f"✅ Age model trained successfully!")
        print(f"📊 Mean Absolute Error: {mae:.2f} years")
        print(f"📊 Root Mean Square Error: {rmse:.2f} years")
        
        # Save model
        with open("age_model.pkl", 'wb') as f:
            pickle.dump(self.age_model, f)
        
        print("✅ Model saved as age_model.pkl")
        return True
    
    def test_models(self):
        """Test the trained models"""
        print("🧪 Testing trained models...")
        
        # Test drowsiness model
        if self.drowsiness_model:
            print("\n🔍 Testing Drowsiness Model:")
            test_features = np.array([[0.25, 0.26, 0.45, 1.2, 50.0, 120]])  # Example features
            prediction = self.drowsiness_model.predict(test_features)
            probability = self.drowsiness_model.predict_proba(test_features)
            
            status = "Drowsy" if prediction[0] == 1 else "Awake"
            confidence = max(probability[0])
            
            print(f"  Prediction: {status}")
            print(f"  Confidence: {confidence:.4f}")
        
        # Test age model
        if self.age_model:
            print("\n🔍 Testing Age Model:")
            # Create dummy test image
            test_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            test_image_normalized = test_image.astype('float32') / 255.0
            test_features = test_image_normalized.flatten().reshape(1, -1)
            
            predicted_age = self.age_model.predict(test_features)[0]
            print(f"  Predicted Age: {predicted_age:.0f} years")
    
    def create_visualization(self):
        """Create visualization of the training results"""
        print("📊 Creating visualizations...")
        
        try:
            # Create a simple visualization
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Drowsiness distribution
            drowsy_counts = [0, 0]  # Awake, Drowsy
            drowsy_labels = ['Awake', 'Drowsy']
            
            awake_dir = os.path.join(self.dataset_path, "awake")
            drowsy_dir = os.path.join(self.dataset_path, "drowsy")
            
            if os.path.exists(awake_dir):
                drowsy_counts[0] = len([f for f in os.listdir(awake_dir) if f.endswith('.jpg')])
            if os.path.exists(drowsy_dir):
                drowsy_counts[1] = len([f for f in os.listdir(drowsy_dir) if f.endswith('.jpg')])
            
            ax1.pie(drowsy_counts, labels=drowsy_labels, autopct='%1.1f%%', startangle=90)
            ax1.set_title('Drowsiness Dataset Distribution')
            
            # Age distribution
            age_ranges = ['18-25', '26-40', '41-60', '61-80']
            age_counts = [0, 0, 0, 0]
            
            age_data_dir = os.path.join(self.dataset_path, "age_data")
            if os.path.exists(age_data_dir):
                for i, category in enumerate(['young', 'adult', 'middle', 'senior']):
                    category_dir = os.path.join(age_data_dir, category)
                    if os.path.exists(category_dir):
                        age_counts[i] = len([f for f in os.listdir(category_dir) if f.endswith('.jpg')])
            
            ax2.bar(age_ranges, age_counts, color=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99'])
            ax2.set_title('Age Dataset Distribution')
            ax2.set_ylabel('Number of Samples')
            
            plt.tight_layout()
            plt.savefig('training_visualization.png', dpi=300, bbox_inches='tight')
            print("✅ Visualization saved as training_visualization.png")
            
        except Exception as e:
            print(f"❌ Visualization creation failed: {e}")

def main():
    """Main function to run the training pipeline"""
    print("🚗 Drowsiness Detection Model Trainer")
    print("=" * 50)
    
    trainer = DrowsinessModelTrainer()
    
    while True:
        print("\n📋 Available Options:")
        print("1. Generate synthetic drowsiness data")
        print("2. Generate synthetic age data")
        print("3. Train drowsiness detection model")
        print("4. Train age prediction model")
        print("5. Test trained models")
        print("6. Create visualizations")
        print("7. Run full training pipeline")
        print("8. Exit")
        
        choice = input("\nEnter your choice (1-8): ").strip()
        
        if choice == '1':
            num_samples = input("Enter number of samples (default 500): ").strip()
            num_samples = int(num_samples) if num_samples.isdigit() else 500
            trainer.generate_synthetic_data(num_samples)
            
        elif choice == '2':
            num_samples = input("Enter number of samples (default 300): ").strip()
            num_samples = int(num_samples) if num_samples.isdigit() else 300
            trainer.generate_age_data(num_samples)
            
        elif choice == '3':
            trainer.train_drowsiness_model()
            
        elif choice == '4':
            trainer.train_age_model()
            
        elif choice == '5':
            trainer.test_models()
            
        elif choice == '6':
            trainer.create_visualization()
            
        elif choice == '7':
            print("🚀 Running full training pipeline...")
            trainer.generate_synthetic_data(500)
            trainer.generate_age_data(300)
            trainer.train_drowsiness_model()
            trainer.train_age_model()
            trainer.test_models()
            trainer.create_visualization()
            print("✅ Full pipeline completed!")
            
        elif choice == '8':
            print("👋 Goodbye!")
            break
            
        else:
            print("❌ Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
