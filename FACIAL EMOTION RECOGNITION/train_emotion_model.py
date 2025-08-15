import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Flatten
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
import os
import cv2

def create_emotion_model():
    """Create a simple CNN model for emotion recognition"""
    model = Sequential([
        # First Convolutional Layer
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1)),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        # Second Convolutional Layer
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        # Third Convolutional Layer
        Conv2D(128, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        # Flatten and Dense Layers
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(7, activation='softmax')  # 7 emotion classes
    ])
    
    return model

def generate_synthetic_data():
    """Generate synthetic data for training (since we don't have real FER2013 dataset)"""
    print("Generating synthetic training data...")
    
    # Emotion labels
    emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    num_samples_per_emotion = 100
    
    X_train = []
    y_train = []
    
    for emotion_idx, emotion in enumerate(emotions):
        print(f"Generating data for {emotion}...")
        
        for i in range(num_samples_per_emotion):
            # Generate random noise image (48x48 grayscale)
            img = np.random.rand(48, 48, 1).astype('float32')
            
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
    
    # Convert to categorical
    y_train = to_categorical(y_train, num_classes=7)
    
    print(f"Generated {len(X_train)} training samples")
    return X_train, y_train

def train_emotion_model():
    """Train the emotion recognition model"""
    print("Creating emotion recognition model...")
    
    # Create model
    model = create_emotion_model()
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Model architecture:")
    model.summary()
    
    # Generate synthetic training data
    X_train, y_train = generate_synthetic_data()
    
    # Split data (80% train, 20% validation)
    split_idx = int(0.8 * len(X_train))
    X_train_split = X_train[:split_idx]
    y_train_split = y_train[:split_idx]
    X_val = X_train[split_idx:]
    y_val = y_train[split_idx:]
    
    print(f"Training samples: {len(X_train_split)}")
    print(f"Validation samples: {len(X_val)}")
    
    # Train model
    print("\nTraining model...")
    history = model.fit(
        X_train_split, y_train_split,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=32,
        verbose=1
    )
    
    # Evaluate model
    print("\nEvaluating model...")
    test_loss, test_accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"Test accuracy: {test_accuracy:.4f}")
    
    # Save model
    model.save('emotion_model.h5')
    print("Model saved as 'emotion_model.h5'")
    
    return model, history

def test_emotion_model():
    """Test the trained emotion model with webcam"""
    print("Testing emotion model with webcam...")
    print("Press 'q' to quit")
    
    # Load model
    try:
        model = tf.keras.models.load_model('emotion_model.h5')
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
                
                # Normalize
                face_roi = face_roi.astype('float32') / 255.0
                face_roi = face_roi.reshape(1, 48, 48, 1)
                
                # Predict emotion
                predictions = model.predict(face_roi, verbose=0)
                emotion_idx = np.argmax(predictions[0])
                emotion = emotions[emotion_idx]
                confidence = predictions[0][emotion_idx]
                
                # Draw rectangle and label
                color = (0, 255, 0) if confidence > 0.5 else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"{emotion}: {confidence:.2f}", 
                           (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Show frame
        cv2.imshow('Emotion Detection Test', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("Emotion Recognition Model Training")
    print("=" * 40)
    
    # Check if model already exists
    if os.path.exists('emotion_model.h5'):
        print("Model already exists. Loading for testing...")
        test_emotion_model()
    else:
        print("No existing model found. Training new model...")
        model, history = train_emotion_model()
        
        # Test the model
        print("\nTraining complete! Testing model...")
        test_emotion_model()
