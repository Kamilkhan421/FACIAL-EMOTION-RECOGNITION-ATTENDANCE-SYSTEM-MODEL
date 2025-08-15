import os
import sys
import importlib
import cv2
import numpy as np

def test_imports():
    """Test if all required packages can be imported"""
    print("🔍 Testing package imports...")
    
    required_packages = [
        'cv2', 'numpy', 'PIL', 'ultralytics', 'torch', 'torchvision',
        'tkinter', 'yaml'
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
            elif package == 'ultralytics':
                import ultralytics
                print(f"✅ {package}: {ultralytics.__version__}")
            elif package == 'torch':
                import torch
                print(f"✅ {package}: {torch.__version__}")
            elif package == 'torchvision':
                import torchvision
                print(f"✅ {package}: {torchvision.__version__}")
            elif package == 'tkinter':
                import tkinter as tk
                print(f"✅ {package}: Available")
            elif package == 'yaml':
                import yaml
                print(f"✅ {package}: Available")
                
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

def test_yolo_model():
    """Test YOLO model loading"""
    print("\n🤖 Testing YOLO model...")
    
    try:
        from ultralytics import YOLO
        
        # Try to load pre-trained model
        print("Loading pre-trained YOLO model...")
        model = YOLO('yolov8n.pt')
        print("✅ Pre-trained YOLO model loaded successfully")
        
        # Test inference on dummy image
        dummy_image = np.random.randint(0, 255, (416, 416, 3), dtype=np.uint8)
        results = model(dummy_image)
        print("✅ YOLO inference test passed")
        
        return True
        
    except Exception as e:
        print(f"❌ YOLO test failed: {str(e)}")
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
        test_dir = "test_animal_detection"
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

def test_animal_classification():
    """Test animal classification logic"""
    print("\n🦁 Testing animal classification...")
    
    try:
        # Test carnivorous animal detection
        carnivorous_animals = ['lion', 'tiger', 'wolf', 'bear', 'shark']
        herbivorous_animals = ['deer', 'elephant', 'cow', 'horse']
        
        def is_carnivorous(animal_name):
            return animal_name.lower() in [a.lower() for a in carnivorous_animals]
        
        # Test cases
        test_cases = [
            ('lion', True),
            ('deer', False),
            ('TIGER', True),
            ('elephant', False)
        ]
        
        all_passed = True
        for animal, expected in test_cases:
            result = is_carnivorous(animal)
            if result == expected:
                print(f"✅ {animal}: {'Carnivorous' if result else 'Not carnivorous'}")
            else:
                print(f"❌ {animal}: Expected {expected}, got {result}")
                all_passed = False
        
        if all_passed:
            print("✅ Animal classification logic working")
            return True
        else:
            print("❌ Animal classification logic failed")
            return False
            
    except Exception as e:
        print(f"❌ Animal classification test failed: {str(e)}")
        return False

def test_dataset_structure():
    """Test dataset directory structure creation"""
    print("\n📊 Testing dataset structure...")
    
    try:
        test_dataset = "test_animal_dataset"
        
        # Create structure
        directories = [
            test_dataset,
            os.path.join(test_dataset, "train"),
            os.path.join(test_dataset, "val"),
            os.path.join(test_dataset, "test")
        ]
        
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory)
                os.makedirs(os.path.join(directory, "images"))
                os.makedirs(os.path.join(directory, "labels"))
        
        # Verify structure
        all_exist = True
        for directory in directories:
            if not os.path.exists(directory):
                all_exist = False
                break
            if not os.path.exists(os.path.join(directory, "images")):
                all_exist = False
                break
            if not os.path.exists(os.path.join(directory, "labels")):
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
    print("🦁 ANIMAL DETECTION SYSTEM TEST SUITE")
    print("=" * 50)
    
    tests = [
        ("Package Imports", test_imports),
        ("Camera Access", test_camera),
        ("YOLO Model", test_yolo_model),
        ("GUI Components", test_gui_components),
        ("File Operations", test_file_operations),
        ("Animal Classification", test_animal_classification),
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
