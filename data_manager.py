"""
Enhanced Data Management for License Plate Detection System
"""

import csv
import json
import os
from datetime import datetime

class DataManager:
    def __init__(self, config):
        self.config = config
        self.results_data = []
        self.session_info = {}
        self.unique_plates = set()  # Track unique license plates
        self.detection_stats = {
            'total_vehicles': 0,
            'plates_detected': 0,
            'unique_plates': 0,
            'by_vehicle_type': {}
        }

        # Enhanced CSV headers
        self.csv_headers = [
            "Timestamp_Logged",      # Wall clock time
            "Video_Time",            # HH:MM:SS.mmm from video start
            "Vehicle_ID",            # Unique tracking ID
            "Vehicle_Type",          # Car, Truck, etc.
            "License_Plate",         # Detected plate text
            "Frame_Number",          # Frame index
            "Detection_Status",      # Success/Failed
            "OCR_Confidence",        # OCR confidence score
            "Vehicle_Confidence",    # Vehicle detection confidence
            "Plate_Position",        # Plate position within vehicle
            "Processing_Method"      # OCR preprocessing method used
        ]

    def start_new_session(self, video_path, fps, frame_size, total_frames):
        """Initialize a new detection session"""
        self.session_info = {
            "start_time": datetime.now().isoformat(timespec="seconds"),
            "video_path": os.path.abspath(video_path),
            "fps": fps,
            "frame_size": {"width": frame_size[0], "height": frame_size[1]},
            "total_frames": total_frames,
            "config_used": {
                "yolo_model": self.config.YOLO_MODEL_PATH,
                "yolo_confidence": self.config.YOLO_CONFIDENCE_THRESHOLD,
                "ocr_confidence": self.config.OCR_MIN_CONFIDENCE,
                "ocr_languages": self.config.OCR_LANGUAGES
            }
        }
        
        # Initialize CSV file with header
        if os.path.exists(self.config.CSV_OUTPUT_PATH):
            # Create backup of existing file
            backup_path = f"{self.config.CSV_OUTPUT_PATH}.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            os.rename(self.config.CSV_OUTPUT_PATH, backup_path)
            print(f"📁 Existing CSV backed up to: {backup_path}")
        
        with open(self.config.CSV_OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.csv_headers)
            writer.writeheader()
        
        print(f"📊 Data logging initialized: {self.config.CSV_OUTPUT_PATH}")

    def add_detection_result(self, vehicle_id, vehicle_type, license_plate, frame_number, 
                           confidence=None, video_time=None, vehicle_confidence=None,
                           plate_position=None, processing_method="standard"):
        """Add a detection result to the dataset"""
        
        # Update statistics
        self.detection_stats['total_vehicles'] = max(self.detection_stats['total_vehicles'], vehicle_id)
        
        if license_plate:
            self.detection_stats['plates_detected'] += 1
            self.unique_plates.add(license_plate)
            self.detection_stats['unique_plates'] = len(self.unique_plates)
        
        # Update vehicle type stats
        if vehicle_type not in self.detection_stats['by_vehicle_type']:
            self.detection_stats['by_vehicle_type'][vehicle_type] = {
                'count': 0, 'plates_detected': 0
            }
        self.detection_stats['by_vehicle_type'][vehicle_type]['count'] += 1
        if license_plate:
            self.detection_stats['by_vehicle_type'][vehicle_type]['plates_detected'] += 1

        # Format plate position
        plate_pos_str = "N/A"
        if plate_position and isinstance(plate_position, (list, tuple)) and len(plate_position) >= 4:
            x, y, w, h = plate_position[:4]
            plate_pos_str = f"({x},{y},{w},{h})"

        # Create row data
        row = {
            "Timestamp_Logged": datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3],
            "Video_Time": video_time or "00:00:00.000",
            "Vehicle_ID": vehicle_id,
            "Vehicle_Type": vehicle_type,
            "License_Plate": license_plate if license_plate else "Not Detected",
            "Frame_Number": frame_number,
            "Detection_Status": "Success" if license_plate else "Failed",
            "OCR_Confidence": self._format_confidence(confidence),
            "Vehicle_Confidence": self._format_confidence(vehicle_confidence),
            "Plate_Position": plate_pos_str,
            "Processing_Method": processing_method
        }
        
        self.results_data.append(row)
        
        # Append immediately to CSV for resilience
        try:
            with open(self.config.CSV_OUTPUT_PATH, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.csv_headers)
                writer.writerow(row)
        except Exception as e:
            print(f"❌ Error writing to CSV: {str(e)}")
        
        # Enhanced console output
        status_icon = "✅" if license_plate else "🔍"
        plate_display = license_plate if license_plate else "Scanning..."
        conf_display = f"{confidence:.2f}" if confidence else "N/A"
        
        print(f"{status_icon} [{row['Video_Time']}] ID {vehicle_id} • {vehicle_type} • Plate: {plate_display} • Conf: {conf_display}")

    def _format_confidence(self, confidence):
        """Format confidence score for CSV"""
        if confidence is None:
            return "N/A"
        if isinstance(confidence, (int, float)):
            return round(float(confidence), 3)
        return str(confidence)

    def get_session_statistics(self):
        """Get current session statistics"""
        detection_rate = 0
        if self.detection_stats['total_vehicles'] > 0:
            detection_rate = (self.detection_stats['plates_detected'] / 
                            self.detection_stats['total_vehicles']) * 100

        stats = {
            "total_vehicles_processed": self.detection_stats['total_vehicles'],
            "plates_detected": self.detection_stats['plates_detected'],
            "unique_plates": self.detection_stats['unique_plates'],
            "detection_rate_percent": round(detection_rate, 2),
            "by_vehicle_type": self.detection_stats['by_vehicle_type']
        }
        
        return stats

    def export_detailed_report(self):
        """Export a detailed analysis report"""
        report_path = os.path.splitext(self.config.CSV_OUTPUT_PATH)[0] + "_report.json"
        
        # Calculate additional statistics
        if self.results_data:
            successful_detections = [r for r in self.results_data if r["Detection_Status"] == "Success"]
            
            # Average confidence scores
            ocr_confidences = []
            vehicle_confidences = []
            
            for result in successful_detections:
                ocr_conf = result.get("OCR_Confidence")
                if ocr_conf != "N/A" and isinstance(ocr_conf, (int, float)):
                    ocr_confidences.append(ocr_conf)
                
                veh_conf = result.get("Vehicle_Confidence")
                if veh_conf != "N/A" and isinstance(veh_conf, (int, float)):
                    vehicle_confidences.append(veh_conf)
            
            avg_ocr_confidence = sum(ocr_confidences) / len(ocr_confidences) if ocr_confidences else 0
            avg_vehicle_confidence = sum(vehicle_confidences) / len(vehicle_confidences) if vehicle_confidences else 0
        else:
            avg_ocr_confidence = 0
            avg_vehicle_confidence = 0

        # Create comprehensive report
        report = {
            "session_info": self.session_info,
            "processing_summary": {
                "total_frames_processed": len(self.results_data),
                "total_vehicles_detected": self.detection_stats['total_vehicles'],
                "total_plates_detected": self.detection_stats['plates_detected'],
                "unique_plates_found": self.detection_stats['unique_plates'],
                "detection_success_rate": f"{(self.detection_stats['plates_detected']/max(1,self.detection_stats['total_vehicles']))*100:.2f}%"
            },
            "quality_metrics": {
                "average_ocr_confidence": round(avg_ocr_confidence, 3),
                "average_vehicle_confidence": round(avg_vehicle_confidence, 3)
            },
            "vehicle_type_breakdown": self.detection_stats['by_vehicle_type'],
            "unique_plates_detected": list(self.unique_plates),
            "processing_timestamp": datetime.now().isoformat(),
            "files_generated": {
                "csv_data": self.config.CSV_OUTPUT_PATH,
                "report": report_path
            }
        }
        
        # Save report
        try:
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            print(f"📈 Detailed report saved: {report_path}")
        except Exception as e:
            print(f"❌ Error saving report: {str(e)}")
        
        return report

    def finalize_and_export(self):
        """Finalize session and export all reports"""
        print("\n" + "="*60)
        print("📊 FINALIZING DATA EXPORT")
        print("="*60)
        
        # Session statistics
        stats = self.get_session_statistics()
        
        print(f"🚗 Total Vehicles Processed: {stats['total_vehicles_processed']}")
        print(f"🔢 License Plates Detected: {stats['plates_detected']}")
        print(f"🆔 Unique Plates Found: {stats['unique_plates']}")
        print(f"📈 Detection Rate: {stats['detection_rate_percent']:.1f}%")
        
        if stats['by_vehicle_type']:
            print("\n📋 Vehicle Type Breakdown:")
            for vehicle_type, data in stats['by_vehicle_type'].items():
                rate = (data['plates_detected'] / data['count']) * 100 if data['count'] > 0 else 0
                print(f"   {vehicle_type}: {data['count']} vehicles, {data['plates_detected']} plates ({rate:.1f}%)")
        
        if self.unique_plates:
            print(f"\n🏷️ Unique Plates Detected:")
            for i, plate in enumerate(sorted(self.unique_plates), 1):
                print(f"   {i:2d}. {plate}")
        
        # Export detailed report
        report = self.export_detailed_report()
        
        print(f"\n💾 Files Generated:")
        print(f"   📊 CSV Data: {self.config.CSV_OUTPUT_PATH}")
        print(f"   📈 Report: {report['files_generated']['report']}")
        
        print("="*60)
        print("✅ DATA EXPORT COMPLETE")
        print("="*60)
        
        return report
    