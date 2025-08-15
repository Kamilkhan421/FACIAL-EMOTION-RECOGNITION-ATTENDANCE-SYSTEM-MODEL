import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
import cv2

class EmotionCNN(nn.Module):
    """PyTorch CNN model for emotion recognition"""
    def __init__(self, num_classes=7):
        super(EmotionCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        
        self.fc1 = nn.Linear(128 * 6 * 6, 256)
        self.fc2 = nn.Linear(256, num_classes)
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Convolutional layers
        x = self.pool(self.relu(self.conv1(x)))
        x = self.dropout(x)
        
        x = self.pool(self.relu(self.conv2(x)))
        x = self.dropout(x)
        
        x = self.pool(self.relu(self.conv3(x)))
        x = self.dropout(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

def generate_synthetic_data():
    """Generate synthetic data for training"""
    print("Generating synthetic training data...")
    
    emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    num_samples_per_emotion = 100
    
    X_train = []
    y_train = []
    
    for emotion_idx, emotion in enumerate(emotions):
        print(f"Generating data for {emotion}...")
        
        for i in range(num_samples_per_emotion):
            # Generate random noise image (48x48 grayscale)
            img = np.random.rand(48, 48).astype('float32')
            
            # Add some structure to make it more realistic
            if emotion == 'Happy':
                # Add smile-like features
                img[20:30, 15:35] += 0.3
            elif emotion == 'Sad':
                # Add frown-like features
                img[25:35, 15:35] -= 0.3
            elif emotion == 'Angry':
                # Add angry features
                img[15:25, 15:35] += 0.4
                img[30:40, 15:35] += 0.4
            
            X_train.append(img)
            y_train.append(emotion_idx)
    
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    print(f"Generated {len(X_train)} training samples")
    return X_train, y_train

def train_emotion_model():
    """Train the emotion recognition model using PyTorch"""
    print("Creating PyTorch emotion recognition model...")
    
    # Check if CUDA is available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create model
    model = EmotionCNN(num_classes=7)
    model.to(device)
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("Model architecture:")
    print(model)
    
    # Generate synthetic training data
    X_train, y_train = generate_synthetic_data()
    
    # Convert to PyTorch tensors
    X_tensor = torch.FloatTensor(X_train).unsqueeze(1)  # Add channel dimension
    y_tensor = torch.LongTensor(y_train)
    
    # Split data (80% train, 20% validation)
    split_idx = int(0.8 * len(X_train))
    X_train_split = X_tensor[:split_idx]
    y_train_split = y_tensor[:split_idx]
    X_val = X_tensor[split_idx:]
    y_val = y_tensor[split_idx:]
    
    print(f"Training samples: {len(X_train_split)}")
    print(f"Validation samples: {len(X_val)}")
    
    # Create data loaders
    train_dataset = TensorDataset(X_train_split, y_train_split)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    val_dataset = TensorDataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Training loop
    print("\nTraining model...")
    num_epochs = 20
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                _, predicted = torch.max(outputs.data, 1)
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()
        
        train_acc = 100 * correct / total
        val_acc = 100 * val_correct / val_total
        
        print(f"Epoch [{epoch+1}/{num_epochs}] - "
              f"Loss: {running_loss/len(train_loader):.4f}, "
              f"Train Acc: {train_acc:.2f}%, "
              f"Val Acc: {val_acc:.2f}%")
    
    # Save model
    torch.save(model.state_dict(), 'emotion_model_pytorch.pth')
    print("Model saved as 'emotion_model_pytorch.pth'")
    
    return model

def test_emotion_model():
    """Test the trained PyTorch emotion model with webcam"""
    print("Testing PyTorch emotion model with webcam...")
    print("Press 'q' to quit")
    
    # Load model
    try:
        model = EmotionCNN(num_classes=7)
        model.load_state_dict(torch.load('emotion_model_pytorch.pth', map_location='cpu'))
        model.eval()
        print("Model loaded successfully!")
    except:
        print("Error: Could not load model. Please train the model first.")
        return
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    # Load face cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_roi = gray[y:y+h, x:x+w]
            
            if face_roi.size > 0:
                # Resize to 48x48
                face_roi = cv2.resize(face_roi, (48, 48))
                
                # Normalize and convert to tensor
                face_roi = face_roi.astype('float32') / 255.0
                face_tensor = torch.FloatTensor(face_roi).unsqueeze(0).unsqueeze(0)
                
                # Predict emotion
                with torch.no_grad():
                    outputs = model(face_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    emotion_idx = torch.argmax(probabilities, dim=1).item()
                    emotion = emotions[emotion_idx]
                    confidence = probabilities[0][emotion_idx].item()
                
                # Draw rectangle and label
                color = (0, 255, 0) if confidence > 0.5 else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"{emotion}: {confidence:.2f}", 
                           (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Show frame
        cv2.imshow('PyTorch Emotion Detection Test', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("PyTorch Emotion Recognition Model Training")
    print("=" * 50)
    
    # Check if model already exists
    if os.path.exists('emotion_model_pytorch.pth'):
        print("Model already exists. Loading for testing...")
        test_emotion_model()
    else:
        print("No existing model found. Training new model...")
        model = train_emotion_model()
        
        # Test the model
        print("\nTraining complete! Testing model...")
        test_emotion_model()
