"""
Configuration file for License Plate Detection System
"""

import os

class Config:
    """Main configuration class"""
    
    # Video Settings
    VIDEO_PATH = "video.mov"  # Change this to your video path
    OUTPUT_VIDEO_PATH = "output_with_detection.mov"
    SAVE_OUTPUT_VIDEO = True
    
    # Model Settings
    YOLO_MODEL_PATH = "yolov8n.pt"  # Options: yolov8n.pt, yolov8s.pt, yolov8m.pt
    YOLO_CONFIDENCE_THRESHOLD = 0.5
    
    # Detection Line Settings
    DETECTION_LINE_POSITION = 0.6  # 0.0 = top, 1.0 = bottom, 0.6 = 60% down
    DETECTION_THRESHOLD = 30  # pixels threshold for line crossing
    
    # Tracking Settings
    TRACKING_DISTANCE_THRESHOLD = 100  # pixels
    TRACK_MAX_CENTER_DIST = 80  # pixels
    TRACK_MAX_IOU_FOR_NEW = 0.3
    TRACK_MAX_AGE_FRAMES = 30  # delete if not seen for N frames
    
    # OCR Settings
    OCR_LANGUAGES = ['en']
    OCR_MIN_CONFIDENCE = 0.4  # Lowered for better detection
    LICENSE_PLATE_MIN_LENGTH = 4  # Increased minimum length
    LICENSE_PLATE_MAX_LENGTH = 12  # Increased maximum length
    
    # License Plate Detection Settings
    PLATE_DETECTION_ENABLED = True
    PLATE_RETRY_FAILED_EVERY_N_FRAMES = 15  # Retry failed detections
    PLATE_MIN_AREA = 200  # Minimum plate area in pixels
    PLATE_MAX_AREA = 15000  # Maximum plate area in pixels
    PLATE_ASPECT_RATIO_MIN = 2.0  # Minimum width/height ratio
    PLATE_ASPECT_RATIO_MAX = 6.0  # Maximum width/height ratio
    
    # Output Settings
    CSV_OUTPUT_PATH = "license_plate_results.csv"
    DISPLAY_VIDEO = True  # Set to False for batch processing
    
    # Display Settings
    MAX_DISPLAY_WIDTH = 1200  # Maximum display width in pixels
    MAX_DISPLAY_HEIGHT = 800  # Maximum display height in pixels
    AUTO_RESIZE_DISPLAY = True  # Automatically resize video for optimal viewing
    
    # Vehicle Classes (COCO dataset)
    VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck
    VEHICLE_CLASS_NAMES = {
        2: "Car",
        3: "Motorcycle", 
        5: "Bus",
        7: "Truck"
    }

class ScenarioConfigs:
    """Pre-defined configurations for different scenarios"""
    
    @staticmethod
    def traffic_intersection():
        """Configuration for traffic intersection monitoring"""
        config = Config()
        config.DETECTION_LINE_POSITION = 0.7
        config.YOLO_MODEL_PATH = "yolov8s.pt"
        config.YOLO_CONFIDENCE_THRESHOLD = 0.6
        config.TRACKING_DISTANCE_THRESHOLD = 80
        config.TRACK_MAX_CENTER_DIST = 60
        return config
    
    @staticmethod
    def parking_entrance():
        """Configuration for parking entrance monitoring"""
        config = Config()
        config.DETECTION_LINE_POSITION = 0.3
        config.YOLO_MODEL_PATH = "yolov8n.pt"
        config.YOLO_CONFIDENCE_THRESHOLD = 0.5
        config.TRACKING_DISTANCE_THRESHOLD = 100
        config.TRACK_MAX_CENTER_DIST = 80
        return config
    
    @staticmethod
    def highway_monitoring():
        """Configuration for highway monitoring"""
        config = Config()
        config.DETECTION_LINE_POSITION = 0.5
        config.YOLO_MODEL_PATH = "yolov8m.pt"
        config.YOLO_CONFIDENCE_THRESHOLD = 0.7
        config.TRACKING_DISTANCE_THRESHOLD = 120
        config.TRACK_MAX_CENTER_DIST = 100
        return config
    
    @staticmethod
    def high_accuracy():
        """Configuration for maximum accuracy"""
        config = Config()
        config.YOLO_MODEL_PATH = "yolov8x.pt"
        config.YOLO_CONFIDENCE_THRESHOLD = 0.8
        config.OCR_MIN_CONFIDENCE = 0.7
        return config
    
    @staticmethod
    def apply(scenario_name):
        """Apply a scenario configuration"""
        scenarios = {
            'traffic': ScenarioConfigs.traffic_intersection,
            'parking': ScenarioConfigs.parking_entrance,
            'highway': ScenarioConfigs.highway_monitoring,
            'high_accuracy': ScenarioConfigs.high_accuracy
        }
        
        if scenario_name in scenarios:
            return scenarios[scenario_name]()
        else:
            print(f"Unknown scenario: {scenario_name}")
            print(f"Available scenarios: {list(scenarios.keys())}")
            return Config()
        