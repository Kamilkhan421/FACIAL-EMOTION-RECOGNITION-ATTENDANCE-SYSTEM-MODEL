import cv2
import numpy as np
import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

class SimpleDrowsinessTrainer:
    def __init__(self):
        """Initialize the trainer"""
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        
    def extract_features(self, image_path, label):
        """Extract features from an image"""
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                return None
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) == 0:
                return None
            
            # Use the first detected face
            x, y, w, h = faces[0]
            face_roi = gray[y:y+h, x:x+w]
            
            # Detect eyes
            eyes = self.eye_cascade.detectMultiScale(face_roi, 1.1, 4)
            
            if len(eyes) < 2:
                return None
            
            # Extract features
            features = []
            
            # Eye aspect ratios
            for (ex, ey, ew, eh) in eyes[:2]:
                ar = eh / ew if ew > 0 else 0
                features.append(ar)
            
            # Face dimensions
            features.append(w / h if h > 0 else 0)  # Face aspect ratio
            
            # Eye positions relative to face
            if len(eyes) >= 2:
                # Sort eyes by x-coordinate
                eyes_sorted = sorted(eyes, key=lambda x: x[0])
                left_eye, right_eye = eyes_sorted[0], eyes_sorted[1]
                
                # Distance between eyes
                eye_distance = abs(right_eye[0] - left_eye[0])
                features.append(eye_distance / w if w > 0 else 0)
                
                # Eye positions relative to face center
                face_center_x = w / 2
                left_eye_center = left_eye[0] + left_eye[2] / 2
                right_eye_center = right_eye[0] + right_eye[2] / 2
                
                features.append(abs(left_eye_center - face_center_x) / w if w > 0 else 0)
                features.append(abs(right_eye_center - face_center_x) / w if w > 0 else 0)
            
            # Add label
            features.append(label)
            
            return features
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None
    
    def create_synthetic_data(self, num_samples=1000):
        """Create synthetic training data for demonstration"""
        print("Creating synthetic training data...")
        
        features_list = []
        
        # Generate synthetic features for drowsy (label 1) and awake (label 0) states
        for i in range(num_samples):
            if i < num_samples // 2:
                # Drowsy features (lower eye aspect ratios)
                label = 1
                eye_ar_left = np.random.uniform(0.1, 0.25)  # Closed eyes
                eye_ar_right = np.random.uniform(0.1, 0.25)
            else:
                # Awake features (higher eye aspect ratios)
                label = 0
                eye_ar_left = np.random.uniform(0.3, 0.5)   # Open eyes
                eye_ar_right = np.random.uniform(0.3, 0.5)
            
            # Generate other features
            face_ar = np.random.uniform(0.8, 1.2)
            eye_distance = np.random.uniform(0.2, 0.4)
            left_eye_pos = np.random.uniform(0.1, 0.3)
            right_eye_pos = np.random.uniform(0.1, 0.3)
            
            features = [eye_ar_left, eye_ar_right, face_ar, eye_distance, left_eye_pos, right_eye_pos, label]
            features_list.append(features)
        
        return features_list
    
    def train_model(self, features_list):
        """Train the drowsiness detection model"""
        print("Training model...")
        
        # Convert to numpy array
        data = np.array(features_list)
        
        # Separate features and labels
        X = data[:, :-1]  # All columns except the last one
        y = data[:, -1]   # Last column (labels)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        self.model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Training completed!")
        print(f"Accuracy: {accuracy:.2f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Awake', 'Drowsy']))
        
        return accuracy, X_test, y_test, y_pred
    
    def save_model(self, filename="drowsiness_model.pkl"):
        """Save the trained model"""
        try:
            with open(filename, 'wb') as f:
                pickle.dump(self.model, f)
            print(f"Model saved to {filename}")
            return True
        except Exception as e:
            print(f"Error saving model: {e}")
            return False
    
    def load_model(self, filename="drowsiness_model.pkl"):
        """Load a trained model"""
        try:
            with open(filename, 'rb') as f:
                self.model = pickle.load(f)
            print(f"Model loaded from {filename}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def predict_drowsiness(self, features):
        """Predict drowsiness using the trained model"""
        if self.model is None:
            print("No model loaded!")
            return None
        
        # Ensure features is 2D array
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        prediction = self.model.predict(features)
        probability = self.model.predict_proba(features)
        
        return {
            'prediction': prediction[0],
            'probability': probability[0],
            'is_drowsy': bool(prediction[0])
        }
    
    def plot_feature_importance(self):
        """Plot feature importance"""
        if self.model is None:
            print("No model loaded!")
            return
        
        feature_names = ['Left Eye AR', 'Right Eye AR', 'Face AR', 'Eye Distance', 'Left Eye Pos', 'Right Eye Pos']
        
        # Get feature importance
        importance = self.model.feature_importances_
        
        # Create plot
        plt.figure(figsize=(10, 6))
        sns.barplot(x=importance, y=feature_names)
        plt.title('Feature Importance for Drowsiness Detection')
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.show()

def main():
    """Main function to run the training"""
    print("🚗 Simple Drowsiness Detection Model Trainer")
    print("=" * 50)
    
    trainer = SimpleDrowsinessTrainer()
    
    while True:
        print("\nChoose an option:")
        print("1. Train new model with synthetic data")
        print("2. Load existing model")
        print("3. Test model prediction")
        print("4. Show feature importance")
        print("5. Exit")
        
        choice = input("Enter your choice (1-5): ").strip()
        
        if choice == '1':
            # Get number of samples
            try:
                num_samples = int(input("Enter number of training samples (default 1000): ") or "1000")
            except ValueError:
                num_samples = 1000
            
            # Create synthetic data
            features_list = trainer.create_synthetic_data(num_samples)
            
            # Train model
            accuracy, X_test, y_test, y_pred = trainer.train_model(features_list)
            
            # Save model
            save_choice = input("Save model? (y/n): ").strip().lower()
            if save_choice == 'y':
                trainer.save_model()
            
        elif choice == '2':
            filename = input("Enter model filename (default: drowsiness_model.pkl): ") or "drowsiness_model.pkl"
            trainer.load_model(filename)
            
        elif choice == '3':
            if trainer.model is None:
                print("Please load or train a model first!")
                continue
            
            print("Enter test features (6 values):")
            try:
                features = []
                feature_names = ['Left Eye AR', 'Right Eye AR', 'Face AR', 'Eye Distance', 'Left Eye Pos', 'Right Eye Pos']
                
                for name in feature_names:
                    value = float(input(f"{name}: "))
                    features.append(value)
                
                features = np.array(features)
                result = trainer.predict_drowsiness(features)
                
                print(f"\nPrediction: {'DROWSY' if result['is_drowsy'] else 'AWAKE'}")
                print(f"Confidence: {max(result['probability']):.2f}")
                
            except ValueError:
                print("Invalid input! Please enter numeric values.")
                
        elif choice == '4':
            trainer.plot_feature_importance()
            
        elif choice == '5':
            print("Goodbye!")
            break
            
        else:
            print("Invalid choice! Please enter 1-5.")

if __name__ == "__main__":
    main()
