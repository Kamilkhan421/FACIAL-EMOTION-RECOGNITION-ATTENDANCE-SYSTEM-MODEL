# Real Time Projects Collection

This repository contains a collection of real-time applications and machine learning projects.

## 🚀 Projects

### 1. Chat App
A real-time chat application built with Flask, SocketIO, and SQLAlchemy.

**Features:**
- User authentication and registration
- Real-time messaging
- Multiple chat rooms
- Message persistence
- Modern web interface

**Tech Stack:**
- Flask
- Flask-SocketIO
- Flask-SQLAlchemy
- Flask-Login
- HTML/CSS/JavaScript

### 2. Facial Emotion Recognition Attendance System
A machine learning-based attendance system that detects faces, recognizes emotions, and tracks student attendance.

**Features:**
- Real-time face detection using OpenCV
- Emotion recognition using PyTorch
- Student photo management
- Time-based attendance tracking (9:30-10:00 AM)
- Excel/CSV export with formatting
- Webcam integration

**Tech Stack:**
- OpenCV (face detection)
- PyTorch (emotion recognition)
- NumPy, Pandas
- OpenPyXL (Excel export)

## 📁 Project Structure

```
Real Time Projects/
├── Chat App/                    # Flask chat application
│   ├── templates/              # HTML templates
│   ├── app.py                  # Main Flask application
│   ├── requirements.txt        # Python dependencies
│   └── README.md              # Chat app documentation
│
├── FACIAL EMOTION RECOGNITION/ # Attendance system
│   ├── attendance_system_opencv.py      # Main system (OpenCV version)
│   ├── add_students_opencv.py          # Student management
│   ├── train_emotion_model_pytorch.py  # Emotion model training
│   ├── test_opencv_system.py           # System testing
│   ├── requirements_opencv_only.txt     # Dependencies (OpenCV only)
│   ├── requirements_pytorch.txt         # Dependencies (PyTorch)
│   ├── WINDOWS_INSTALL.md              # Windows setup guide
│   └── README.md                       # Detailed documentation
│
└── .gitignore                  # Git ignore rules
```

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+ (Python 3.11 recommended for best compatibility)
- pip package manager
- Webcam (for facial recognition system)

### Quick Start

#### Chat App
```bash
cd "Chat App"
pip install -r requirements.txt
python app.py
```

#### Facial Emotion Recognition System
```bash
cd "FACIAL EMOTION RECOGNITION"

# Install OpenCV-only dependencies (recommended)
pip install -r requirements_opencv_only.txt

# Test the system
python test_opencv_system.py

# Train emotion model
python train_emotion_model_pytorch.py

# Add students
python add_students_opencv.py

# Run attendance system
python attendance_system_opencv.py
```

## 🔧 System Requirements

### For Facial Emotion Recognition:
- **Python**: 3.8-3.11 (TensorFlow compatibility) or 3.13+ (PyTorch version)
- **RAM**: 4GB+ recommended
- **Camera**: Webcam or USB camera
- **OS**: Windows, macOS, or Linux

### For Chat App:
- **Python**: 3.8+
- **RAM**: 2GB+ recommended
- **Browser**: Modern web browser

## 📚 Documentation

Each project has its own detailed README with:
- Installation instructions
- Usage examples
- Troubleshooting guides
- API documentation (where applicable)

## 🐛 Troubleshooting

### Common Issues:

1. **OpenCV Installation**: Use `requirements_opencv_only.txt` for easier installation
2. **Python Version**: TensorFlow requires Python 3.8-3.11, PyTorch works with 3.13+
3. **Camera Access**: Ensure no other applications are using the camera
4. **Dependencies**: Install Visual Studio Build Tools on Windows if needed

### Getting Help:
- Check the project-specific README files
- Run test scripts to diagnose issues
- Check Windows installation guide for Windows-specific problems

## 🤝 Contributing

Feel free to contribute to any project:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🎯 Future Enhancements

### Planned Features:
- GUI for attendance system
- Mobile app versions
- Cloud deployment options
- Additional ML models
- Real-time analytics dashboard

---

**Happy Coding! 🚀**
