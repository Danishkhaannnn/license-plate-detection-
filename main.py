"""
Main License Plate Detection System (no predefined line)
"""

import cv2
import os
import sys
from datetime import timedelta
from config import Config, ScenarioConfigs  # keep your existing config module
from vehicle_tracker import VehicleTracker
from license_plate_ocr import LicensePlateOCR
from visualization import VideoVisualizer
from data_manager import DataManager


class LicensePlateSystem:
    def __init__(self, config: Config):
        self.config = config
        self.tracker = VehicleTracker(config)
        self.ocr = LicensePlateOCR(config)
        self.vis = VideoVisualizer(config)
        self.data_manager = DataManager(config)

    @staticmethod
    def _format_ts(seconds_float: float) -> str:
        # HH:MM:SS.mmm from seconds
        if seconds_float < 0 or seconds_float is None:
            return "00:00:00.000"
        td = timedelta(seconds=float(seconds_float))
        # format with milliseconds
        total_seconds = int(td.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = (total_seconds % 60)
        millis = int((td.total_seconds() - total_seconds) * 1000)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"

    def process_video(self, video_path: str = None, output_video_path: str = None) -> bool:
        video_path = video_path or self.config.VIDEO_PATH
        output_video_path = output_video_path or self.config.OUTPUT_VIDEO_PATH

        if not os.path.exists(video_path):
            print(f"❌ Error: Video file '{video_path}' not found!")
            return False

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("❌ Error: Could not open video.")
            return False

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        # prepare output writer if enabled
        writer = None
        if self.config.SAVE_OUTPUT_VIDEO:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        # start a new session
        self.data_manager.start_new_session(
            video_path=video_path,
            fps=fps,
            frame_size=(width, height),
            total_frames=total_frames
        )

        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                video_time_s = frame_idx / fps

                # Update tracker (detect + track vehicles); returns dict of tracks
                tracks = self.tracker.update(frame, frame_idx, fps)

                # Process each tracked vehicle for license plate detection
                for tid, t in tracks.items():
                    # Process OCR for new tracks or retry failed detections periodically
                    should_process_ocr = (
                        not t.get("ocr_done") or  # Never processed
                        (not t.get("license_plate") and 
                         frame_idx - t.get("last_ocr_frame", 0) >= self.config.PLATE_RETRY_FAILED_EVERY_N_FRAMES)
                    )
                    
                    if should_process_ocr:
                        x1, y1, x2, y2 = map(int, t["bbox"])
                        x1 = max(0, x1); y1 = max(0, y1)
                        x2 = min(width - 1, x2); y2 = min(height - 1, y2)
                        
                        print(f"🔍 Processing vehicle ID {tid} ({t.get('label', 'Vehicle')}) for license plate...")
                        
                        # Extract license plate using OCR
                        vehicle_bbox = (x1, y1, x2, y2)
                        ocr_result = self.ocr.process_vehicle_for_plate(frame, vehicle_bbox)
                        
                        if ocr_result:
                            license_plate_text = ocr_result['text']
                            confidence = ocr_result['confidence']
                            plate_bbox = ocr_result.get('plate_bbox')
                            
                            print(f"✅ License plate detected: {license_plate_text} (confidence: {confidence:.2f})")
                            
                            # Store plate info in track
                            t["license_plate"] = license_plate_text
                            t["plate_confidence"] = confidence
                            t["plate_bbox"] = plate_bbox
                            
                            # Save successful detection to CSV
                            self.data_manager.add_detection_result(
                                vehicle_id=tid,
                                vehicle_type=t.get("label", "Vehicle"),
                                license_plate=license_plate_text,
                                frame_number=frame_idx,
                                confidence=confidence,
                                video_time=self._format_ts(t.get("first_seen_s", video_time_s)),
                                vehicle_confidence=t.get("conf", 0),
                                plate_position=plate_bbox,
                                processing_method="advanced_ocr"
                            )
                        else:
                            print(f"❌ No license plate detected for vehicle ID {tid}")
                            # Store failed attempt info
                            t["license_plate"] = None
                            t["plate_confidence"] = 0.0
                        
                        # Mark as processed (for this attempt)
                        t["ocr_done"] = True
                        t["last_ocr_frame"] = frame_idx

                # draw overlay (boxes + ids + HUD)
                frame_drawn = self.vis.draw_vehicles(frame.copy(), tracks)

                if writer is not None:
                    writer.write(frame_drawn)

                if self.config.DISPLAY_VIDEO:
                    key = self.vis.display_frame(frame_drawn, "License Plate Detection System")
                    if key == ord('q'):
                        print("⏹️ Stopping video processing...")
                        break

                frame_idx += 1

        finally:
            cap.release()
            if writer:
                writer.release()
            if self.config.DISPLAY_VIDEO:
                cv2.destroyAllWindows()

            # finalize CSV + reports
            self.data_manager.finalize_and_export()

        print("✅ Processing complete.")
        return True


def main():
    # optional scenario preset - but ScenarioConfigs needs apply method
    config = Config()  # Use default config for now
    
    system = LicensePlateSystem(config)
    system.process_video()

if __name__ == "__main__":
    main()

