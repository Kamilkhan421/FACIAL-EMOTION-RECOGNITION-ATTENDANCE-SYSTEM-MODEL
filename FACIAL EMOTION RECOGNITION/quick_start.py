#!/usr/bin/env python3
"""
Quick Start Script for Facial Emotion Recognition Attendance System
This script guides you through the setup process step by step.
"""

import os
import sys
import subprocess
import time

def print_header():
    """Print a nice header"""
    print("=" * 60)
    print("🎓 FACIAL EMOTION RECOGNITION ATTENDANCE SYSTEM")
    print("=" * 60)
    print()

def print_step(step_num, title, description):
    """Print a formatted step"""
    print(f"📋 STEP {step_num}: {title}")
    print(f"   {description}")
    print()

def run_command(command, description):
    """Run a command and handle the result"""
    print(f"🔄 {description}...")
    print(f"   Running: {command}")
    
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print("   ✅ Success!")
            if result.stdout:
                print(f"   Output: {result.stdout.strip()}")
        else:
            print("   ❌ Failed!")
            if result.stderr:
                print(f"   Error: {result.stderr.strip()}")
            return False
    except Exception as e:
        print(f"   ❌ Exception: {e}")
        return False
    
    print()
    return True

def check_file_exists(filename, description):
    """Check if a file exists"""
    if os.path.exists(filename):
        print(f"   ✅ {description} found: {filename}")
        return True
    else:
        print(f"   ❌ {description} not found: {filename}")
        return False

def interactive_step(step_num, title, description, command=None):
    """Handle an interactive step"""
    print_step(step_num, title, description)
    
    if command:
        print(f"   Command to run: {command}")
    
    response = input("   Press Enter when ready, or 's' to skip this step: ").strip().lower()
    
    if response == 's':
        print("   ⏭️  Step skipped.")
        return True
    
    if command:
        return run_command(command, f"Executing {title.lower()}")
    
    return True

def main():
    """Main quick start process"""
    print_header()
    
    print("🚀 Welcome to the Quick Start Guide!")
    print("This will help you set up the attendance system step by step.")
    print()
    
    # Step 1: Check Python and pip
    print_step(1, "Check Python Environment", "Verifying Python and pip are available")
    
    python_version = subprocess.run("python --version", shell=True, capture_output=True, text=True)
    pip_version = subprocess.run("pip --version", shell=True, capture_output=True, text=True)
    
    if python_version.returncode == 0:
        print(f"   ✅ Python: {python_version.stdout.strip()}")
    else:
        print("   ❌ Python not found. Please install Python 3.8+")
        return False
    
    if pip_version.returncode == 0:
        print(f"   ✅ pip: {pip_version.stdout.strip()}")
    else:
        print("   ❌ pip not found. Please install pip")
        return False
    
    print()
    
    # Step 2: Install dependencies
    print_step(2, "Install Dependencies", "Installing required Python packages")
    
    print("   Trying simple requirements first (more compatible)...")
    if not run_command("pip install -r requirements_simple.txt", "Installing dependencies (simple)"):
        print("⚠️  Simple installation failed. Trying specific versions...")
        if not run_command("pip install -r requirements.txt", "Installing dependencies (specific versions)"):
            print("⚠️  Some dependencies may have failed to install.")
            print("   This is common on Windows. You may need to:")
            print("   1. Install Visual Studio Build Tools")
            print("   2. Install CMake")
            print("   3. Try: pip install dlib-binary")
            print()
            
            response = input("   Continue anyway? (y/n): ").strip().lower()
            if response != 'y':
                return False
    
    # Step 3: Test system
    print_step(3, "Test System Components", "Running system tests to ensure everything works")
    
    if not run_command("python test_system.py", "Running system tests"):
        print("⚠️  Some tests failed. This may prevent the system from working properly.")
        response = input("   Continue anyway? (y/n): ").strip().lower()
        if response != 'y':
            return False
    
    # Step 4: Train emotion model
    print_step(4, "Train Emotion Model", "Creating the emotion recognition model")
    print("   This step will take 5-10 minutes and requires:")
    print("   - Sufficient RAM (4GB+ recommended)")
    print("   - Stable power supply")
    print("   - No other heavy applications running")
    print()
    
    response = input("   Ready to train the model? (y/n): ").strip().lower()
    if response == 'y':
        if not run_command("python train_emotion_model.py", "Training emotion model"):
            print("⚠️  Model training failed. You can try again later.")
            print("   The system will work with basic emotion detection.")
    
    # Step 5: Add students
    print_step(5, "Add Students", "Adding student photos to the system")
    print("   You'll need:")
    print("   - Student photos (or webcam to capture them)")
    print("   - Good lighting")
    print("   - Clear face visibility")
    print()
    
    response = input("   Ready to add students? (y/n): ").strip().lower()
    if response == 'y':
        if not run_command("python add_students.py", "Opening student management"):
            print("⚠️  Could not open student management.")
            print("   You can add students manually by:")
            print("   1. Creating a 'known_faces' folder")
            print("   2. Adding student photos (name.jpg)")
    
    # Step 6: Run attendance system
    print_step(6, "Start Attendance System", "Running the main attendance system")
    print("   The system will:")
    print("   - Open your webcam")
    print("   - Detect faces and emotions")
    print("   - Mark attendance during 9:30-10:00 AM")
    print("   - Save data to Excel/CSV files")
    print()
    
    response = input("   Ready to start the attendance system? (y/n): ").strip().lower()
    if response == 'y':
        print("   🎯 Starting attendance system...")
        print("   Controls:")
        print("   - Press 'q' to quit")
        print("   - Press 's' to save attendance data")
        print("   - System only works during 9:30-10:00 AM")
        print()
        
        # Give user time to read
        time.sleep(3)
        
        if not run_command("python attendance_system.py", "Starting attendance system"):
            print("⚠️  Could not start attendance system.")
            print("   Check the error messages above.")
    
    # Final instructions
    print("=" * 60)
    print("🎉 SETUP COMPLETE!")
    print("=" * 60)
    print()
    print("📚 Next Steps:")
    print("1. Add student photos using: python add_students.py")
    print("2. Run the system: python attendance_system.py")
    print("3. Check the README.md for detailed instructions")
    print("4. Customize settings in attendance_system.py")
    print()
    print("🔧 Troubleshooting:")
    print("- Run: python test_system.py to diagnose issues")
    print("- Check README.md for common problems")
    print("- Ensure camera is not used by other applications")
    print()
    print("📁 Generated Files:")
    print("- attendance_YYYYMMDD.xlsx (daily reports)")
    print("- attendance_YYYYMMDD.csv (backup)")
    print("- emotion_model.h5 (trained model)")
    print()
    print("Good luck with your attendance system! 🎓")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Setup interrupted by user.")
        print("You can run this script again anytime to continue setup.")
    except Exception as e:
        print(f"\n\n❌ Setup failed with error: {e}")
        print("Please check the error and try again.")
