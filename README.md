# License Plate Detection System

An intelligent vehicle tracking and license plate recognition system using YOLOv8 for vehicle detection, Deep SORT-inspired tracking, and EasyOCR for license plate extraction.

## 🚀 Features

- ✅ Real-time vehicle detection and tracking using YOLOv8
- ✅ Multi-vehicle tracking with unique ID assignment
- ✅ Advanced license plate detection using morphology, contours, and edge detection
- ✅ OCR-based license plate text extraction with EasyOCR
- ✅ Multiple preprocessing techniques (CLAHE, adaptive thresholding, bilateral filtering)
- ✅ Automatic retry mechanism for failed plate detections
- ✅ Comprehensive CSV and JSON reporting with detection statistics
- ✅ Vehicle classification (Car, Motorcycle, Bus, Truck)
- ✅ Configurable scenario presets (traffic intersection, parking, highway)
- ✅ Session management with unique plate tracking
- ✅ Real-time video output with annotated detections

## 📋 Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (optional, for faster processing)
- Video file for processing (MP4, MOV, AVI formats supported)

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd license-plate-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

**Required packages:**
- ultralytics (YOLOv8)
- opencv-python
- easyocr
- pandas
- torch
- torchvision
- numpy
- Pillow

### 3. Download YOLO Model

The system will automatically download YOLOv8 models on first run. Available models:
- `yolov8n.pt` - Nano (fastest, default)
- `yolov8s.pt` - Small
- `yolov8m.pt` - Medium
- `yolov8x.pt` - Extra Large (most accurate)

## 🎯 Quick Start

### Basic Usage
```bash
python main.py
```

This will process the default video specified in `config.py`.

### Using Scenario Presets
```python
from config import ScenarioConfigs

# Traffic intersection monitoring
config = ScenarioConfigs.traffic_intersection()

# Parking entrance monitoring
config = ScenarioConfigs.parking_entrance()

# Highway monitoring
config = ScenarioConfigs.highway_monitoring()

# High accuracy mode
config = ScenarioConfigs.high_accuracy()
```

## ⚙️ Configuration

Edit `config.py` to customize settings:

### Video Settings
```python
VIDEO_PATH = "video.mov"  # Input video path
OUTPUT_VIDEO_PATH = "output_with_detection.mov"
SAVE_OUTPUT_VIDEO = True
DISPLAY_VIDEO = True  # Show real-time processing
```

### Detection Settings
```python
YOLO_MODEL_PATH = "yolov8n.pt"  # Model selection
YOLO_CONFIDENCE_THRESHOLD = 0.5  # Detection confidence
```

### Tracking Settings
```python
TRACKING_DISTANCE_THRESHOLD = 100  # pixels
TRACK_MAX_CENTER_DIST = 80  # Maximum center distance for tracking
TRACK_MAX_AGE_FRAMES = 30  # Delete if not seen for N frames
```

### OCR Settings
```python
OCR_LANGUAGES = ['en']  # Supported languages
OCR_MIN_CONFIDENCE = 0.4  # Minimum OCR confidence
LICENSE_PLATE_MIN_LENGTH = 4  # Minimum plate text length
LICENSE_PLATE_MAX_LENGTH = 12  # Maximum plate text length
```

### License Plate Detection
```python
PLATE_RETRY_FAILED_EVERY_N_FRAMES = 15  # Retry failed detections
PLATE_MIN_AREA = 200  # Minimum plate area in pixels
PLATE_MAX_AREA = 15000  # Maximum plate area in pixels
PLATE_ASPECT_RATIO_MIN = 2.0  # Width/height ratio
PLATE_ASPECT_RATIO_MAX = 6.0
```

## 📊 Output Files

The system generates three output files:

### 1. CSV Data (`license_plate_results.csv`)
Contains detailed detection records:
- Timestamp (wall clock and video time)
- Vehicle ID and type
- License plate text
- Frame number
- Detection status (Success/Failed)
- OCR and vehicle confidence scores
- Plate position coordinates
- Processing method used

### 2. JSON Report (`license_plate_results_report.json`)
Comprehensive session statistics:
- Session information (video details, FPS, frame size)
- Processing summary (total vehicles, plates detected, success rate)
- Quality metrics (average confidence scores)
- Vehicle type breakdown
- Unique plates list
- File generation details

### 3. Annotated Video (`output_with_detection.mov`)
Video output with:
- Bounding boxes around vehicles
- Vehicle IDs and types
- Detected license plates overlayed
- Real-time statistics panel

## 🏗️ System Architecture
```
┌─────────────────────────────────────────────────┐
│                   main.py                       │
│          (Main Processing Loop)                 │
└─────────────┬───────────────────────────────────┘
              │
              ├──► vehicle_tracker.py
              │    (YOLOv8 Detection + Tracking)
              │
              ├──► license_plate_ocr.py
              │    (Plate Detection + OCR)
              │    ├─ Morphological detection
              │    ├─ Contour-based detection
              │    ├─ Edge-based detection
              │    └─ Multi-method preprocessing
              │
              ├──► visualization.py
              │    (Frame Annotation + Display)
              │
              └──► data_manager.py
                   (CSV/JSON Export + Statistics)
```

## 🔧 Key Components

### Vehicle Tracker (`vehicle_tracker.py`)
- YOLOv8-based vehicle detection
- Nearest-center tracking algorithm with IoU validation
- Track ID assignment and lifecycle management
- Support for multiple vehicle classes (Car, Motorcycle, Bus, Truck)

### License Plate OCR (`license_plate_ocr.py`)
- **Multi-method plate detection:**
  - Morphological operations
  - Contour analysis
  - Edge detection
- **Advanced preprocessing:**
  - CLAHE (Contrast Limited Adaptive Histogram Equalization)
  - Adaptive thresholding
  - Bilateral filtering
  - Gaussian blur + Otsu thresholding
- **Text validation and cleaning:**
  - Character corrections (O→0, I→1, etc.)
  - Length validation
  - Alphanumeric pattern matching

### Data Manager (`data_manager.py`)
- Real-time CSV logging
- Session statistics tracking
- Unique plate detection
- Vehicle type breakdown analysis
- Comprehensive JSON report generation

## 📈 Performance Optimization

### For Faster Processing
- Use YOLOv8n (nano) model
- Reduce `PLATE_RETRY_FAILED_EVERY_N_FRAMES` value
- Disable video display (`DISPLAY_VIDEO = False`)
- Lower `YOLO_CONFIDENCE_THRESHOLD`

### For Higher Accuracy
- Use YOLOv8x (extra large) model
- Increase `OCR_MIN_CONFIDENCE` threshold
- Enable GPU processing (automatic with CUDA)
- Adjust plate aspect ratio and area constraints

## 🛣️ Scenario Presets

### Traffic Intersection
```python
config = ScenarioConfigs.traffic_intersection()
# Optimized for: Urban traffic monitoring
# Detection line: 70% down from top
# Model: YOLOv8s (balanced)
```

### Parking Entrance
```python
config = ScenarioConfigs.parking_entrance()
# Optimized for: Close-range vehicle entry
# Detection line: 30% down from top
# Model: YOLOv8n (fast)
```

### Highway Monitoring
```python
config = ScenarioConfigs.highway_monitoring()
# Optimized for: High-speed vehicles
# Detection line: 50% (center)
# Model: YOLOv8m (accurate)
```

### High Accuracy Mode
```python
config = ScenarioConfigs.high_accuracy()
# Optimized for: Maximum detection accuracy
# Model: YOLOv8x (most accurate)
# Higher confidence thresholds
```

## 🧪 Example Usage
```python
from config import Config
from main import LicensePlateSystem

# Initialize with custom config
config = Config()
config.VIDEO_PATH = "traffic_video.mp4"
config.YOLO_CONFIDENCE_THRESHOLD = 0.6
config.OCR_MIN_CONFIDENCE = 0.5

# Create and run system
system = LicensePlateSystem(config)
system.process_video()
```

## 📊 Output Statistics Example
```
==========================================================
📊 FINALIZING DATA EXPORT
==========================================================
🚗 Total Vehicles Processed: 45
🔢 License Plates Detected: 38
🆔 Unique Plates Found: 35
📈 Detection Rate: 84.4%

📋 Vehicle Type Breakdown:
   Car: 32 vehicles, 28 plates (87.5%)
   Motorcycle: 8 vehicles, 6 plates (75.0%)
   Bus: 3 vehicles, 3 plates (100.0%)
   Truck: 2 vehicles, 1 plates (50.0%)

🏷️ Unique Plates Detected:
    1. ABC123
    2. XYZ789
    ...

💾 Files Generated:
   📊 CSV Data: license_plate_results.csv
   📈 Report: license_plate_results_report.json
==========================================================
✅ DATA EXPORT COMPLETE
==========================================================
```

## 🐛 Troubleshooting

### Issue: Low detection rate
**Solution:** 
- Reduce `OCR_MIN_CONFIDENCE` threshold
- Adjust `PLATE_ASPECT_RATIO` range
- Try different YOLO model sizes
- Increase `PLATE_RETRY_FAILED_EVERY_N_FRAMES`

### Issue: False detections
**Solution:**
- Increase `YOLO_CONFIDENCE_THRESHOLD`
- Increase `OCR_MIN_CONFIDENCE`
- Adjust `LICENSE_PLATE_MIN_LENGTH` and `MAX_LENGTH`

### Issue: Slow processing
**Solution:**
- Use YOLOv8n model
- Disable video display
- Enable GPU (CUDA)
- Reduce video resolution

### Issue: OCR not working
**Solution:**
- Check EasyOCR installation
- Verify language support (`OCR_LANGUAGES`)
- Check plate image preprocessing quality

## 📝 License

This project is licensed under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Test thoroughly
4. Submit a pull request

## 📧 Support

For issues or questions, please open an issue on GitHub.

---

**Made with ❤️ using YOLOv8 and EasyOCR**