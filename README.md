# Driver Fatigue Detection System

A real-time driver fatigue detection system using computer vision and facial landmark analysis. This Advanced Driver Assistance System (ADAS) monitors a driver's eyes and mouth to detect drowsiness and yawning, triggering an audio alarm when fatigue is detected.

## Features

- **Real-time Face Detection**: Detects the driver's face using dlib's frontal face detector
- **Eye Monitoring**: Calculates Eye Aspect Ratio (EAR) to detect closed eyes/drowsiness
- **Yawn Detection**: Calculates Mouth Aspect Ratio (MAR) to detect yawning
- **Audio Alerts**: Triggers a beep alarm when drowsiness or yawning is detected
- **Live Visual Feedback**: 
  - Displays facial landmarks (eyes and mouth)
  - Shows current status (AWAKE, DROWSY, YAWNING, etc.)
  - Real-time metrics display (EAR, MAR, frame counters)
- **Facial Landmark Tracking**: Uses 68-point facial landmark detection for precise feature analysis

## Requirements

- Python 3.6+
- OpenCV (cv2)
- dlib
- NumPy
- A working webcam

## Installation

1. **Clone or download this repository**

2. **Install dependencies**
   ```bash
   pip install opencv-python dlib numpy
   ```

3. **Download the facial landmark predictor**
   - Download `shape_predictor_68_face_landmarks.dat` from [dlib's official repository](http://dlib.net/files/)
   - Place the file in the same directory as `fatigue_detection.py`

## Usage

Run the script with:
```bash
python fatigue_detection.py
```

### Controls
- **Press 'q'** to quit the application

### Output Display
The video window shows:
- **Status**: Current driver state (AWAKE, DROWSY, YAWNING, or DROWSY + YAWNING)
- **Closed Eyes Frames**: Number of consecutive frames with closed eyes
- **Yawn Frames**: Number of consecutive frames with yawning detected
- **EAR (Eye Aspect Ratio)**: Value between 0 and 1 (lower = more closed)
- **MAR (Mouth Aspect Ratio)**: Value between 0 and 1 (higher = more open)

### Status Colors
- **Green**: AWAKE - Driver is alert
- **Red**: DROWSY - Driver's eyes have been closed for too long
- **Cyan**: YAWNING - Driver is yawning
- **Red**: DROWSY + YAWNING - Both conditions detected

## Configuration

You can adjust the following parameters in `fatigue_detection.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EAR_THRESHOLD` | 0.23 | Eye Aspect Ratio threshold for detecting closed eyes |
| `MAR_THRESHOLD` | 0.60 | Mouth Aspect Ratio threshold for detecting yawning |
| `DROWSY_FRAMES_THRESHOLD` | 15 | Frames with closed eyes before triggering drowsy alert |
| `YAWN_FRAMES_THRESHOLD` | 10 | Frames of yawning before triggering yawn alert |

## How It Works

### Eye Aspect Ratio (EAR)
The EAR is calculated using the Euclidean distances between the eye landmarks:
```
EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
```
- Lower EAR values indicate more closed eyes
- An EAR below the threshold for consecutive frames triggers a drowsy alert

### Mouth Aspect Ratio (MAR)
The MAR is calculated using the Euclidean distances between mouth landmarks:
```
MAR = (||p2 - p10|| + ||p4 - p8||) / (2 * ||p1 - p7||)
```
- Higher MAR values indicate a more open mouth (yawning)
- An MAR above the threshold for consecutive frames triggers a yawn alert

## Project Structure

```
driver_fatigue_detection/
├── fatigue_detection.py              # Main script
├── shape_predictor_68_face_landmarks.dat  # Facial landmark model
└── README.md                          # This file
```

## Troubleshooting

### "Impossible to load shape_predictor_68_face_landmarks.dat"
- Ensure the file is in the same directory as the script
- Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
- Decompress the .bz2 file

### Webcam not working
- Check that your webcam is connected and not in use by another application
- Verify camera permissions are granted

### Inaccurate detection
- Improve lighting conditions
- Ensure your face is clearly visible to the camera
- Adjust `EAR_THRESHOLD` and `MAR_THRESHOLD` based on your environment

## Limitations

- Requires good lighting conditions for accurate face detection
- Works best with frontal face views
- Single face detection (monitors only the largest detected face)
- Requires a compatible webcam

## Future Improvements

- Multi-face support for detecting passenger fatigue
- Head position monitoring (nodding off detection)
- Blink frequency analysis
- Recording of fatigue events
- Machine learning-based fatigue classification
- Support for different lighting conditions
- Integration with vehicle CAN bus for speed/throttle monitoring

## License

This project is provided as-is for educational and safety purposes.

## Author

Created as an Advanced Driver Assistance System (ADAS) solution for driver safety monitoring.

---

**Disclaimer**: This system should not be relied upon as the sole means of preventing accidents. Always maintain full attention while driving and follow all traffic laws.
