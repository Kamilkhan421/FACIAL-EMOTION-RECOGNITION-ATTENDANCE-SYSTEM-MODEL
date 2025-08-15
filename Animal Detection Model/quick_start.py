#!/usr/bin/env python3
"""
🦁 Animal Detection Model - Quick Start Guide
==============================================

This script will help you get started with the Animal Detection Model quickly.
It will check dependencies, install missing packages, and guide you through setup.
"""

import os
import sys
import subprocess
import importlib

def print_header():
    """Print the application header"""
    print("🦁" + "="*60 + "🦁")
    print("           ANIMAL DETECTION MODEL - QUICK START")
    print("🦁" + "="*60 + "🦁")
    print()

def check_python_version():
    """Check if Python version is compatible"""
    print("🐍 Checking Python version...")
    
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} - Compatible")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} - Requires Python 3.8+")
        return False

def check_pip():
    """Check if pip is available"""
    print("\n📦 Checking pip availability...")
    
    try:
        import pip
        print("✅ pip is available")
        return True
    except ImportError:
        print("❌ pip not found. Please install pip first.")
        return False

def install_package(package_name, version=None):
    """Install a Python package"""
    try:
        if version:
            package_spec = f"{package_name}=={version}"
        else:
            package_spec = package_name
        
        print(f"📥 Installing {package_spec}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_spec])
        print(f"✅ {package_name} installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install {package_name}: {e}")
        return False

def check_and_install_dependencies():
    """Check and install required dependencies"""
    print("\n🔍 Checking dependencies...")
    
    dependencies = [
        ("opencv-python", "4.9.0.80"),
        ("ultralytics", "8.1.2"),
        ("torch", "2.1.2"),
        ("torchvision", "0.16.2"),
        ("numpy", "1.26.4"),
        ("Pillow", "10.2.0"),
        ("matplotlib", "3.8.3"),
        ("seaborn", "0.13.2"),
        ("pandas", "2.2.1"),
        ("scikit-learn", "1.4.0")
    ]
    
    missing_packages = []
    
    for package, version in dependencies:
        try:
            importlib.import_module(package.replace("-", "_"))
            print(f"✅ {package} already installed")
        except ImportError:
            print(f"❌ {package} not found")
            missing_packages.append((package, version))
    
    if missing_packages:
        print(f"\n📥 Installing {len(missing_packages)} missing packages...")
        
        for package, version in missing_packages:
            if not install_package(package, version):
                print(f"⚠️ Warning: Failed to install {package}")
        
        print("\n🔄 Verifying installations...")
        failed_installations = []
        
        for package, version in missing_packages:
            try:
                importlib.import_module(package.replace("-", "_"))
                print(f"✅ {package} verified")
            except ImportError:
                print(f"❌ {package} still not available")
                failed_installations.append(package)
        
        if failed_installations:
            print(f"\n⚠️ Some packages failed to install: {', '.join(failed_installations)}")
            print("Please install them manually or check your internet connection.")
            return False
    else:
        print("\n✅ All dependencies are already installed!")
    
    return True

def test_system():
    """Test the system components"""
    print("\n🧪 Testing system components...")
    
    try:
        # Test basic imports
        import cv2
        print("✅ OpenCV imported successfully")
        
        import numpy as np
        print("✅ NumPy imported successfully")
        
        from PIL import Image
        print("✅ PIL imported successfully")
        
        # Test YOLO
        try:
            from ultralytics import YOLO
            print("✅ Ultralytics imported successfully")
        except ImportError:
            print("❌ Ultralytics import failed")
            return False
        
        # Test GUI components
        try:
            import tkinter as tk
            print("✅ Tkinter available")
        except ImportError:
            print("❌ Tkinter not available")
            return False
        
        print("✅ All system components working!")
        return True
        
    except Exception as e:
        print(f"❌ System test failed: {e}")
        return False

def run_demo():
    """Run a quick demo"""
    print("\n🎬 Running quick demo...")
    
    try:
        # Test YOLO with dummy image
        from ultralytics import YOLO
        import numpy as np
        
        print("Loading YOLO model...")
        model = YOLO('yolov8n.pt')
        
        print("Creating test image...")
        test_image = np.random.randint(0, 255, (416, 416, 3), dtype=np.uint8)
        
        print("Running inference...")
        results = model(test_image)
        
        print("✅ Demo completed successfully!")
        print("🎉 Your Animal Detection Model is ready to use!")
        return True
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        return False

def show_next_steps():
    """Show next steps for the user"""
    print("\n" + "="*60)
    print("🚀 NEXT STEPS")
    print("="*60)
    print()
    print("1. 🖼️  Test with images:")
    print("   python animal_detection_gui.py")
    print()
    print("2. 🎥  Test with videos:")
    print("   - Load video files through the GUI")
    print("   - Use the 'Load Video' button")
    print()
    print("3. 📷  Test with camera:")
    print("   - Click 'Start Camera' in the GUI")
    print("   - Ensure your webcam is connected")
    print()
    print("4. 🎓  Train custom model:")
    print("   python train_animal_model.py")
    print()
    print("5. 🧪  Run system tests:")
    print("   python test_animal_detection.py")
    print()
    print("📚 For detailed instructions, see README.md")
    print("🐛 For troubleshooting, check the troubleshooting section")

def main():
    """Main function"""
    print_header()
    
    # Check Python version
    if not check_python_version():
        print("❌ Python version check failed. Please upgrade to Python 3.8+")
        return
    
    # Check pip
    if not check_pip():
        print("❌ pip check failed. Please install pip first.")
        return
    
    # Install dependencies
    if not check_and_install_dependencies():
        print("❌ Dependency installation failed.")
        return
    
    # Test system
    if not test_system():
        print("❌ System test failed.")
        return
    
    # Run demo
    if not run_demo():
        print("❌ Demo failed.")
        return
    
    # Show next steps
    show_next_steps()
    
    print("\n" + "="*60)
    print("🎉 SETUP COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\n🦁 Your Animal Detection Model is ready to use!")
    print("📖 Check README.md for detailed usage instructions.")
    print("🚀 Happy animal detecting!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Setup interrupted by user.")
        print("You can run this script again later to complete the setup.")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        print("Please check the error message and try again.")
