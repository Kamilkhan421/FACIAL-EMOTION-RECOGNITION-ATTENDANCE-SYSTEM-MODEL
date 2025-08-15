# Facial Emotion Recognition Attendance System

This project implements a real-time attendance system that uses facial recognition and emotion detection to automatically mark student attendance during specific time windows.

## Features

- **Facial Recognition**: Automatically identifies known students from a database
- **Emotion Detection**: Detects and records student emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
- **Time-based Operation**: Only works during specified attendance hours (9:30 AM - 10:00 AM)
- **Automatic Data Storage**: Saves attendance data to both Excel (.xlsx) and CSV (.csv) files
- **Real-time Processing**: Live video feed with face detection and emotion analysis
- **Student Management**: Easy addition/removal of students from the system

## Requirements

### System Requirements
- Python 3.8 or higher
- Webcam for video capture
- Sufficient RAM (4GB+ recommended for real-time processing)

### Python Dependencies
Install the required packages using:

```bash
pip install -r requirements.txt
```

**Note**: Some packages like `dlib` and `face-recognition` may require additional system dependencies on Windows. If you encounter issues:

1. Install Visual Studio Build Tools
2. Install CMake
3. Try installing pre-compiled wheels: `pip install dlib-binary`

## Installation & Setup

### 1. Clone/Download the Project
Ensure all files are in the `FACIAL EMOTION RECOGNITION` directory.

### 2. Install Dependencies
```bash
cd "FACIAL EMOTION RECOGNITION"
pip install -r requirements.txt
```

### 3. Train the Emotion Model
Before using the attendance system, you need to train the emotion recognition model:

```bash
python train_emotion_model.py
```

This will:
- Create a simple CNN model for emotion recognition
- Generate synthetic training data
- Train the model for 20 epochs
- Save the trained model as `emotion_model.h5`
- Test the model with your webcam

**Training Time**: Approximately 5-10 minutes depending on your system.

### 4. Add Students to the System
Use the student management utility to add student photos:

```bash
python add_students.py
```

Choose option 1 to add new students:
- Enter the student's name
- Position them in front of the camera
- Press 'c' to capture the photo
- The system will verify the face encoding can be computed

**Important**: Ensure good lighting and clear face visibility for accurate recognition.

## Usage

### Running the Attendance System

```bash
python attendance_system.py
```

The system will:
1. Check if it's within attendance hours (9:30-10:00 AM)
2. Open your webcam
3. Start detecting faces in real-time
4. Identify known students and mark them present
5. Detect and record emotions
6. Display results on screen

### Controls
- **'q'**: Quit the system
- **'s'**: Save attendance data to Excel/CSV files

### During Operation
- **Green boxes**: Known students (attendance marked)
- **Red boxes**: Unknown faces
- **Real-time display**: Shows current time, faces detected, and instructions

## File Structure

```
FACIAL EMOTION RECOGNITION/
├── attendance_system.py      # Main attendance system
├── train_emotion_model.py    # Emotion model training script
├── add_students.py          # Student management utility
├── requirements.txt          # Python dependencies
├── README.md                # This file
├── known_faces/             # Directory for student photos (auto-created)
├── emotion_model.h5         # Trained emotion model (created after training)
└── attendance_YYYYMMDD.xlsx # Daily attendance reports (auto-created)
```

## Output Files

### Excel Report (.xlsx)
- **Columns**: Name, Date, Time, Time Slot, Status, Emotion
- **Formatting**: Professional styling with headers and auto-sized columns
- **Naming**: `attendance_YYYYMMDD.xlsx` (e.g., `attendance_20241208.xlsx`)

### CSV Backup (.csv)
- Same data as Excel file
- Useful for data analysis or import into other systems
- Naming: `attendance_YYYYMMDD.csv`

## Customization

### Changing Attendance Hours
Edit the `attendance_system.py` file:

```python
self.start_time = time(9, 30)  # 9:30 AM
self.end_time = time(10, 0)    # 10:00 AM
```

### Adding More Emotions
Modify the emotion labels in both files:

```python
self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
```

### Adjusting Face Recognition Sensitivity
Modify the tolerance in `attendance_system.py`:

```python
matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding, tolerance=0.6)
```

- Lower values (e.g., 0.5): More strict matching
- Higher values (e.g., 0.7): More lenient matching

## Troubleshooting

### Common Issues

1. **Camera Not Opening**
   - Check if another application is using the camera
   - Verify camera permissions
   - Try changing camera index: `cv2.VideoCapture(1)` instead of `cv2.VideoCapture(0)`

2. **Face Recognition Errors**
   - Ensure student photos are clear and well-lit
   - Check that photos contain only one face
   - Verify the `known_faces` directory exists and contains photos

3. **Model Training Issues**
   - Ensure TensorFlow is properly installed
   - Check available GPU memory if using GPU acceleration
   - Try reducing batch size or epochs if memory issues occur

4. **Performance Issues**
   - Reduce frame processing frequency by changing `process_every_n_frames`
   - Lower camera resolution
   - Close other applications to free up system resources

### Performance Optimization

- **Frame Processing**: The system processes every 3rd frame by default for efficiency
- **Face Detection**: Uses OpenCV's Haar cascades for fast face detection
- **Emotion Prediction**: Only runs on detected faces, not entire frames

## Advanced Features

### Real-time Monitoring
The system provides live feedback:
- Current time display
- Face count
- Recognition status
- Emotion predictions

### Automatic Data Management
- Prevents duplicate entries for the same student on the same day
- Updates existing entries with new emotion data
- Automatic file naming with date stamps

### Error Handling
- Graceful handling of camera failures
- Automatic data saving on exit
- Validation of face encodings before saving

## Future Enhancements

Potential improvements for the system:
- **Database Integration**: Connect to SQL/NoSQL databases
- **Web Interface**: Browser-based monitoring and control
- **Advanced Analytics**: Attendance patterns and emotion trends
- **Multi-camera Support**: Handle multiple classroom cameras
- **Cloud Storage**: Upload attendance data to cloud services
- **Mobile App**: Remote monitoring and control

## Support

If you encounter issues:
1. Check the troubleshooting section above
2. Verify all dependencies are properly installed
3. Ensure your system meets the requirements
4. Check that the camera is working with other applications

## License

This project is created for educational purposes. Feel free to modify and extend it according to your needs.

---

**Note**: This system is designed for educational and demonstration purposes. For production use in real educational institutions, additional security measures, data privacy compliance, and robust error handling should be implemented.
