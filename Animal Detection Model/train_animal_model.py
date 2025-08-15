import os
import yaml
import shutil
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import random

class AnimalModelTrainer:
    def __init__(self):
        self.dataset_path = "animal_dataset"
        self.train_path = os.path.join(self.dataset_path, "train")
        self.val_path = os.path.join(self.dataset_path, "val")
        self.test_path = os.path.join(self.dataset_path, "test")
        
        # Animal classes for detection
        self.animal_classes = [
            'lion', 'tiger', 'wolf', 'bear', 'deer', 'elephant', 'giraffe', 
            'zebra', 'cow', 'horse', 'sheep', 'goat', 'pig', 'rabbit', 
            'squirrel', 'fox', 'raccoon', 'eagle', 'hawk', 'owl', 'crow',
            'duck', 'chicken', 'shark', 'fish', 'snake', 'spider'
        ]
        
        # Create dataset structure
        self.create_dataset_structure()
        
    def create_dataset_structure(self):
        """Create the dataset directory structure"""
        directories = [self.dataset_path, self.train_path, self.val_path, self.test_path]
        
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory)
                os.makedirs(os.path.join(directory, "images"))
                os.makedirs(os.path.join(directory, "labels"))
        
        print("✅ Dataset directory structure created")
    
    def create_dataset_yaml(self):
        """Create the dataset configuration YAML file"""
        dataset_config = {
            'path': os.path.abspath(self.dataset_path),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': len(self.animal_classes),
            'names': self.animal_classes
        }
        
        yaml_path = os.path.join(self.dataset_path, "dataset.yaml")
        with open(yaml_path, 'w') as f:
            yaml.dump(dataset_config, f, default_flow_style=False)
        
        print("✅ Dataset configuration file created")
        return yaml_path
    
    def generate_synthetic_data(self, num_samples=1000):
        """Generate synthetic animal images for training (placeholder)"""
        print("🔄 Generating synthetic training data...")
        
        # This is a placeholder for synthetic data generation
        # In a real scenario, you would:
        # 1. Collect real animal images
        # 2. Use data augmentation techniques
        # 3. Label the images with bounding boxes
        
        for i in range(min(num_samples, 100)):  # Limit for demo
            # Create a simple colored rectangle as placeholder
            img = np.random.randint(0, 255, (416, 416, 3), dtype=np.uint8)
            
            # Add some random shapes to simulate animals
            color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            cv2.rectangle(img, (100, 100), (300, 300), color, -1)
            
            # Save image
            img_path = os.path.join(self.train_path, "images", f"animal_{i:04d}.jpg")
            cv2.imwrite(img_path, img)
            
            # Create corresponding label file (YOLO format)
            # Format: class_id x_center y_center width height
            label_path = os.path.join(self.train_path, "labels", f"animal_{i:04d}.txt")
            with open(label_path, 'w') as f:
                # Random class and bounding box
                class_id = random.randint(0, len(self.animal_classes) - 1)
                x_center = random.uniform(0.2, 0.8)
                y_center = random.uniform(0.2, 0.8)
                width = random.uniform(0.1, 0.4)
                height = random.uniform(0.1, 0.4)
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        print(f"✅ Generated {min(num_samples, 100)} synthetic training samples")
    
    def prepare_real_dataset(self, source_images_dir):
        """Prepare real animal images for training"""
        if not os.path.exists(source_images_dir):
            print(f"⚠️ Source directory {source_images_dir} not found")
            return
        
        print("🔄 Preparing real dataset...")
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend([f for f in os.listdir(source_images_dir) if f.lower().endswith(ext)])
        
        if not image_files:
            print("⚠️ No image files found in source directory")
            return
        
        # Split into train/val/test (70/20/10)
        random.shuffle(image_files)
        total = len(image_files)
        train_count = int(0.7 * total)
        val_count = int(0.2 * total)
        
        # Copy files to appropriate directories
        for i, filename in enumerate(image_files):
            source_path = os.path.join(source_images_dir, filename)
            
            if i < train_count:
                dest_dir = self.train_path
            elif i < train_count + val_count:
                dest_dir = self.val_path
            else:
                dest_dir = self.test_path
            
            # Copy image
            img_dest = os.path.join(dest_dir, "images", filename)
            shutil.copy2(source_path, img_dest)
            
            # Copy label if exists
            label_filename = filename.rsplit('.', 1)[0] + '.txt'
            label_source = os.path.join(source_images_dir, label_filename)
            if os.path.exists(label_source):
                label_dest = os.path.join(dest_dir, "labels", label_filename)
                shutil.copy2(label_source, label_dest)
        
        print(f"✅ Prepared dataset: {train_count} train, {val_count} val, {total - train_count - val_count} test")
    
    def train_model(self, epochs=100, batch_size=16, imgsz=416):
        """Train the YOLO model on the animal dataset"""
        print("🚀 Starting model training...")
        
        # Create dataset config
        yaml_path = self.create_dataset_yaml()
        
        # Initialize model
        model = YOLO('yolov8n.pt')  # Start with pre-trained YOLOv8 nano
        
        # Train the model
        try:
            results = model.train(
                data=yaml_path,
                epochs=epochs,
                batch=batch_size,
                imgsz=imgsz,
                patience=20,
                save=True,
                project='animal_detection',
                name='trained_model'
            )
            
            print("✅ Training completed successfully!")
            print(f"📊 Training results saved in: animal_detection/trained_model/")
            
            # Copy best model to main directory
            best_model_path = "animal_detection/trained_model/weights/best.pt"
            if os.path.exists(best_model_path):
                shutil.copy2(best_model_path, "animal_detection_model.pt")
                print("✅ Best model copied to: animal_detection_model.pt")
            
            return True
            
        except Exception as e:
            print(f"❌ Training failed: {str(e)}")
            return False
    
    def validate_model(self, model_path="animal_detection_model.pt"):
        """Validate the trained model"""
        if not os.path.exists(model_path):
            print(f"⚠️ Model file {model_path} not found")
            return
        
        print("🔍 Validating model...")
        
        try:
            model = YOLO(model_path)
            
            # Validate on validation set
            results = model.val(data=os.path.join(self.dataset_path, "dataset.yaml"))
            
            print("✅ Validation completed!")
            print(f"📊 mAP50: {results.box.map50:.4f}")
            print(f"📊 mAP50-95: {results.box.map:.4f}")
            
        except Exception as e:
            print(f"❌ Validation failed: {str(e)}")
    
    def test_model_on_image(self, image_path, model_path="animal_detection_model.pt"):
        """Test the trained model on a single image"""
        if not os.path.exists(model_path):
            print(f"⚠️ Model file {model_path} not found")
            return
        
        if not os.path.exists(image_path):
            print(f"⚠️ Image file {image_path} not found")
            return
        
        print(f"🔍 Testing model on: {image_path}")
        
        try:
            model = YOLO(model_path)
            
            # Run inference
            results = model(image_path)
            
            # Process results
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    print(f"📸 Detections in {os.path.basename(image_path)}:")
                    for i, box in enumerate(boxes):
                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        class_name = self.animal_classes[class_id]
                        print(f"  {i+1}. {class_name}: {confidence:.3f}")
                else:
                    print("  No animals detected")
            
        except Exception as e:
            print(f"❌ Testing failed: {str(e)}")

def main():
    """Main function to run the training pipeline"""
    print("🦁 Animal Detection Model Trainer")
    print("=" * 50)
    
    trainer = AnimalModelTrainer()
    
    while True:
        print("\n📋 Available Options:")
        print("1. Generate synthetic training data")
        print("2. Prepare real dataset")
        print("3. Train model")
        print("4. Validate model")
        print("5. Test model on image")
        print("6. Run full training pipeline")
        print("7. Exit")
        
        choice = input("\nEnter your choice (1-7): ").strip()
        
        if choice == '1':
            num_samples = input("Enter number of synthetic samples (default 1000): ").strip()
            num_samples = int(num_samples) if num_samples.isdigit() else 1000
            trainer.generate_synthetic_data(num_samples)
            
        elif choice == '2':
            source_dir = input("Enter source images directory path: ").strip()
            trainer.prepare_real_dataset(source_dir)
            
        elif choice == '3':
            epochs = input("Enter number of epochs (default 100): ").strip()
            epochs = int(epochs) if epochs.isdigit() else 100
            trainer.train_model(epochs=epochs)
            
        elif choice == '4':
            trainer.validate_model()
            
        elif choice == '5':
            image_path = input("Enter image path to test: ").strip()
            trainer.test_model_on_image(image_path)
            
        elif choice == '6':
            print("🚀 Running full training pipeline...")
            trainer.generate_synthetic_data(500)
            trainer.train_model(epochs=50)
            trainer.validate_model()
            print("✅ Full pipeline completed!")
            
        elif choice == '7':
            print("👋 Goodbye!")
            break
            
        else:
            print("❌ Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
