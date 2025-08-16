import os
import sys
import importlib
import cv2
import numpy as np

def test_imports():
    """Test if all required packages can be imported"""
    print("🔍 Testing package imports...")
    
    required_packages = [
        'cv2', 'numpy', 'PIL', 'dlib', 'face_recognition', 'ultralytics', 
        'torch', 'torchvision', 'sklearn', 'matplotlib', 'seaborn'
    ]
    
    failed_imports = []
    
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
                print(f"✅ {package}: {cv2.__version__}")
            elif package == 'numpy':
                import numpy as np
                print(f"✅ {package}: {np.__version__}")
            elif package == 'PIL':
                from PIL import Image
                print(f"✅ {package}: {Image.__version__}")
            elif package == 'dlib':
                import dlib
                print(f"✅ {package}: {dlib.__version__}")
            elif package == 'face_recognition':
                import face_recognition
                print(f"✅ {package}: {face_recognition.__version__}")
            elif package == 'ultralytics':
                import ultralytics
                print(f"✅ {package}: {ultralytics.__version__}")
            elif package == 'torch':
                import torch
                print(f"✅ {package}: {torch.__version__}")
            elif package == 'torchvision':
                import torchvision
                print(f"✅ {package}: {torchvision.__version__}")
            elif package == 'sklearn':
                import sklearn
                print(f"✅ {package}: {sklearn.__version__}")
            elif package == 'matplotlib':
                import matplotlib
                print(f"✅ {package}: {matplotlib.__version__}")
            elif package == 'seaborn':
                import seaborn
                print(f"✅ {package}: {seaborn.__version__}")
                
        except ImportError as e:
            print(f"❌ {package}: {str(e)}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\n⚠️ Failed imports: {', '.join(failed_imports)}")
        return False
    else:
        print("\n✅ All packages imported successfully!")
        return True

def test_camera():
    """Test camera access"""
    print("\n📷 Testing camera access...")
    
    try:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"✅ Camera working - Frame size: {frame.shape}")
                cap.release()
                return True
            else:
                print("❌ Camera opened but couldn't read frame")
                cap.release()
                return False
        else:
            print("❌ Could not open camera")
            return False
    except Exception as e:
        print(f"❌ Camera test failed: {str(e)}")
        return False

def test_face_detection():
    """Test face detection functionality"""
    print("\n👤 Testing face detection...")
    
    try:
        import dlib
        
        # Test dlib face detector
        detector = dlib.get_frontal_face_detector()
        print("✅ Dlib face detector loaded successfully")
        
        # Test with dummy image
        dummy_image = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        faces = detector(dummy_image)
        print(f"✅ Face detection working - Found {len(faces)} faces in dummy image")
        
        return True
        
    except Exception as e:
        print(f"❌ Face detection test failed: {str(e)}")
        return False

def test_facial_landmarks():
    """Test facial landmark detection"""
    print("\n🎯 Testing facial landmarks...")
    
    try:
        import dlib
        
        # Check if landmark predictor file exists
        predictor_path = "shape_predictor_68_face_landmarks.dat"
        if not os.path.exists(predictor_path):
            print(f"⚠️ Landmark predictor file not found: {predictor_path}")
            print("   Please download the file from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
            return False
        
        # Test landmark predictor
        predictor = dlib.shape_predictor(predictor_path)
        print("✅ Facial landmark predictor loaded successfully")
        
        # Test with dummy image
        detector = dlib.get_frontal_face_detector()
        dummy_image = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        faces = detector(dummy_image)
        
        if len(faces) > 0:
            landmarks = predictor(dummy_image, faces[0])
            print(f"✅ Landmark detection working - Found {landmarks.num_parts} landmark points")
            return True
        else:
            print("⚠️ No faces detected in dummy image for landmark testing")
            return False
        
    except Exception as e:
        print(f"❌ Facial landmarks test failed: {str(e)}")
        return False

def test_drowsiness_models():
    """Test drowsiness and age prediction models"""
    print("\n🤖 Testing drowsiness models...")
    
    try:
        # Test drowsiness model
        drowsiness_model_path = "drowsiness_model.pkl"
        if os.path.exists(drowsiness_model_path):
            import pickle
            with open(drowsiness_model_path, 'rb') as f:
                drowsiness_model = pickle.load(f)
            print("✅ Drowsiness model loaded successfully")
        else:
            print("⚠️ Drowsiness model not found. Please train the model first.")
            return False
        
        # Test age model
        age_model_path = "age_model.pkl"
        if os.path.exists(age_model_path):
            with open(age_model_path, 'rb') as f:
                age_model = pickle.load(f)
            print("✅ Age prediction model loaded successfully")
        else:
            print("⚠️ Age prediction model not found. Please train the model first.")
            return False
        
        # Test model predictions
        test_features = np.array([[0.25, 0.26, 0.45, 1.2, 50.0, 120]])  # Example features
        drowsiness_pred = drowsiness_model.predict(test_features)
        print(f"✅ Drowsiness prediction working - Result: {drowsiness_pred[0]}")
        
        # Test age prediction
        test_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        test_image_normalized = test_image.astype('float32') / 255.0
        test_features = test_image_normalized.flatten().reshape(1, -1)
        age_pred = age_model.predict(test_features)
        print(f"✅ Age prediction working - Result: {age_pred[0]:.0f} years")
        
        return True
        
    except Exception as e:
        print(f"❌ Model testing failed: {str(e)}")
        return False

def test_gui_components():
    """Test GUI components"""
    print("\n🖥️ Testing GUI components...")
    
    try:
        import tkinter as tk
        from PIL import Image, ImageTk
        
        # Test basic GUI creation
        root = tk.Tk()
        root.withdraw()  # Hide the window
        
        # Test image display
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        pil_image = Image.fromarray(test_image)
        photo = ImageTk.PhotoImage(pil_image)
        
        label = tk.Label(root, image=photo)
        label.image = photo
        
        root.destroy()
        print("✅ GUI components working")
        return True
        
    except Exception as e:
        print(f"❌ GUI test failed: {str(e)}")
        return False

def test_file_operations():
    """Test file operations"""
    print("\n📁 Testing file operations...")
    
    try:
        # Test directory creation
        test_dir = "test_drowsiness_detection"
        if not os.path.exists(test_dir):
            os.makedirs(test_dir)
        
        # Test file writing
        test_file = os.path.join(test_dir, "test.txt")
        with open(test_file, 'w') as f:
            f.write("Test content")
        
        # Test file reading
        with open(test_file, 'r') as f:
            content = f.read()
        
        # Cleanup
        os.remove(test_file)
        os.rmdir(test_dir)
        
        print("✅ File operations working")
        return True
        
    except Exception as e:
        print(f"❌ File operations test failed: {str(e)}")
        return False

def test_drowsiness_algorithms():
    """Test drowsiness detection algorithms"""
    print("\n😴 Testing drowsiness algorithms...")
    
    try:
        # Test eye aspect ratio calculation
        def calculate_eye_ar(points):
            """Calculate eye aspect ratio from landmark points"""
            # Vertical distances
            A = np.linalg.norm(points[1] - points[5])
            B = np.linalg.norm(points[2] - points[4])
            # Horizontal distance
            C = np.linalg.norm(points[0] - points[3])
            # Calculate EAR
            ear = (A + B) / (2.0 * C) if C > 0 else 0
            return ear
        
        # Test with dummy points
        dummy_points = np.array([
            [0, 0], [10, 5], [20, 10], [30, 5], [40, 0], [20, 0]
        ])
        
        ear = calculate_eye_ar(dummy_points)
        print(f"✅ Eye aspect ratio calculation working - Result: {ear:.4f}")
        
        # Test drowsiness classification
        def classify_drowsiness(eye_ar, mouth_ar, eye_threshold=0.21, mouth_threshold=0.6):
            """Classify if person is drowsy"""
            eyes_closed = eye_ar < eye_threshold
            mouth_open = mouth_ar > mouth_threshold
            return eyes_closed or mouth_open
        
        # Test cases
        test_cases = [
            (0.25, 0.4, False),  # Awake
            (0.15, 0.4, True),   # Drowsy (closed eyes)
            (0.25, 0.7, True),   # Drowsy (yawning)
            (0.15, 0.7, True)    # Drowsy (both)
        ]
        
        all_passed = True
        for eye_ar, mouth_ar, expected in test_cases:
            result = classify_drowsiness(eye_ar, mouth_ar)
            if result == expected:
                print(f"✅ Test case: Eye AR={eye_ar}, Mouth AR={mouth_ar} -> {'Drowsy' if result else 'Awake'}")
            else:
                print(f"❌ Test case failed: Eye AR={eye_ar}, Mouth AR={mouth_ar} -> Expected {expected}, got {result}")
                all_passed = False
        
        if all_passed:
            print("✅ All drowsiness algorithm tests passed")
            return True
        else:
            print("❌ Some drowsiness algorithm tests failed")
            return False
            
    except Exception as e:
        print(f"❌ Drowsiness algorithms test failed: {str(e)}")
        return False

def test_dataset_structure():
    """Test dataset directory structure creation"""
    print("\n📊 Testing dataset structure...")
    
    try:
        test_dataset = "test_drowsiness_dataset"
        
        # Create structure
        directories = [
            test_dataset,
            os.path.join(test_dataset, "awake"),
            os.path.join(test_dataset, "drowsy"),
            os.path.join(test_dataset, "age_data")
        ]
        
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory)
        
        # Verify structure
        all_exist = True
        for directory in directories:
            if not os.path.exists(directory):
                all_exist = False
                break
        
        # Cleanup
        import shutil
        if os.path.exists(test_dataset):
            shutil.rmtree(test_dataset)
        
        if all_exist:
            print("✅ Dataset structure creation working")
            return True
        else:
            print("❌ Dataset structure creation failed")
            return False
            
    except Exception as e:
        print(f"❌ Dataset structure test failed: {str(e)}")
        return False

def run_all_tests():
    """Run all tests and provide summary"""
    print("🚗 DROWSINESS DETECTION SYSTEM TEST SUITE")
    print("=" * 50)
    
    tests = [
        ("Package Imports", test_imports),
        ("Camera Access", test_camera),
        ("Face Detection", test_face_detection),
        ("Facial Landmarks", test_facial_landmarks),
        ("Drowsiness Models", test_drowsiness_models),
        ("GUI Components", test_gui_components),
        ("File Operations", test_file_operations),
        ("Drowsiness Algorithms", test_drowsiness_algorithms),
        ("Dataset Structure", test_dataset_structure)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {str(e)}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:25} {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
    elif passed >= total * 0.8:
        print("⚠️ Most tests passed. System should work with minor issues.")
    else:
        print("❌ Many tests failed. Please check dependencies and setup.")
    
    return passed, total

if __name__ == "__main__":
    run_all_tests()
