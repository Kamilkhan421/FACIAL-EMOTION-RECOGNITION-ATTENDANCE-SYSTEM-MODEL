#!/usr/bin/env python3
"""
Test script for the Facial Emotion Recognition Attendance System
This script tests all major components to ensure they're working correctly.
"""

import os
import sys
import importlib
import cv2
import numpy as np

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing package imports...")
    
    required_packages = [
        'cv2',
        'numpy',
        'face_recognition',
        'pandas',
        'openpyxl',
        'tensorflow'
    ]
    
    failed_imports = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"✓ {package} imported successfully")
        except ImportError as e:
            print(f"✗ {package} import failed: {e}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\nFailed to import: {', '.join(failed_imports)}")
        print("Please install missing packages using: pip install -r requirements.txt")
        return False
    
    print("All packages imported successfully!\n")
    return True

def test_camera():
    """Test if camera can be accessed"""
    print("Testing camera access...")
    
    try:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print("✓ Camera accessed successfully")
                print(f"  Frame size: {frame.shape}")
                cap.release()
                return True
            else:
                print("✗ Camera opened but couldn't read frame")
                cap.release()
                return False
        else:
            print("✗ Could not open camera")
            return False
    except Exception as e:
        print(f"✗ Camera test failed: {e}")
        return False

def test_face_detection():
    """Test face detection functionality"""
    print("Testing face detection...")
    
    try:
        # Create a simple test image with a face-like pattern
        test_image = np.random.rand(100, 100, 3).astype('uint8')
        
        # Test OpenCV face detection
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        if face_cascade.empty():
            print("✗ Could not load face cascade classifier")
            return False
        
        # Test face_recognition library
        import face_recognition
        rgb_image = cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_image)
        
        print("✓ Face detection libraries working")
        return True
        
    except Exception as e:
        print(f"✗ Face detection test failed: {e}")
        return False

def test_emotion_model():
    """Test emotion model functionality"""
    print("Testing emotion model...")
    
    try:
        import tensorflow as tf
        
        # Check if model file exists
        if os.path.exists('emotion_model.h5'):
            print("✓ Emotion model file found")
            
            # Try to load the model
            try:
                model = tf.keras.models.load_model('emotion_model.h5')
                print("✓ Emotion model loaded successfully")
                print(f"  Model input shape: {model.input_shape}")
                print(f"  Model output shape: {model.output_shape}")
                return True
            except Exception as e:
                print(f"✗ Could not load emotion model: {e}")
                return False
        else:
            print("⚠ Emotion model file not found")
            print("  Run 'python train_emotion_model.py' to create the model")
            return False
            
    except Exception as e:
        print(f"✗ Emotion model test failed: {e}")
        return False

def test_file_operations():
    """Test file creation and writing operations"""
    print("Testing file operations...")
    
    try:
        import pandas as pd
        from openpyxl import Workbook
        
        # Test pandas DataFrame creation
        test_data = {
            'Name': ['Test Student'],
            'Date': ['2024-12-08'],
            'Time': ['09:30:00'],
            'Status': ['Present'],
            'Emotion': ['Happy']
        }
        
        df = pd.DataFrame(test_data)
        print("✓ Pandas DataFrame created successfully")
        
        # Test Excel writing
        test_excel = 'test_attendance.xlsx'
        df.to_excel(test_excel, index=False)
        
        if os.path.exists(test_excel):
            print("✓ Excel file created successfully")
            os.remove(test_excel)  # Clean up
            print("✓ Test file cleaned up")
        else:
            print("✗ Excel file creation failed")
            return False
        
        # Test CSV writing
        test_csv = 'test_attendance.csv'
        df.to_csv(test_csv, index=False)
        
        if os.path.exists(test_csv):
            print("✓ CSV file created successfully")
            os.remove(test_csv)  # Clean up
            print("✓ Test file cleaned up")
        else:
            print("✗ CSV file creation failed")
            return False
        
        return True
        
    except Exception as e:
        print(f"✗ File operations test failed: {e}")
        return False

def test_directory_structure():
    """Test if required directories exist or can be created"""
    print("Testing directory structure...")
    
    required_dirs = ['known_faces']
    
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            try:
                os.makedirs(dir_name)
                print(f"✓ Created directory: {dir_name}")
            except Exception as e:
                print(f"✗ Could not create directory {dir_name}: {e}")
                return False
        else:
            print(f"✓ Directory exists: {dir_name}")
    
    return True

def run_all_tests():
    """Run all system tests"""
    print("=" * 50)
    print("FACIAL EMOTION RECOGNITION SYSTEM TEST")
    print("=" * 50)
    
    tests = [
        ("Package Imports", test_imports),
        ("Camera Access", test_camera),
        ("Face Detection", test_face_detection),
        ("Emotion Model", test_emotion_model),
        ("File Operations", test_file_operations),
        ("Directory Structure", test_directory_structure)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        print("-" * len(test_name))
        
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ Test failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Run 'python train_emotion_model.py' to train the emotion model")
        print("2. Run 'python add_students.py' to add student photos")
        print("3. Run 'python attendance_system.py' to start the attendance system")
    else:
        print("⚠ Some tests failed. Please fix the issues before using the system.")
        print("\nCommon solutions:")
        print("- Install missing packages: pip install -r requirements.txt")
        print("- Ensure camera is not being used by other applications")
        print("- Check system requirements and dependencies")
    
    return passed == total

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
