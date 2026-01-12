import cv2

def _draw_enhanced_info_panel(self, frame, tracks, width, height):
        """Draw enhanced information panel with license plate statistics"""
        # Background for info panel
        panel_height = 140
        cv2.rectangle(frame, (0, 0), (450, panel_height), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, 0), (450, panel_height), (255, 255, 255), 2)
        
        # Info text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        color = (255, 255, 255)
        
        # Count vehicles and detected plates
        total_vehicles = len(tracks)
        detected_plates = sum(1 for t in tracks.values() if t.get("license_plate"))
...
class VideoVisualizer:
    def __init__(self, config):
        self.config = config

    def draw_vehicles(self, frame, tracks):
        for tid, t in tracks.items():
            x1, y1, x2, y2 = map(int, t["bbox"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
            label = f'ID {tid} • {t.get("label","Vehicle")}'
            cv2.putText(frame, label, (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        # minimal HUD
        cv2.putText(frame, f"Active tracks: {len(tracks)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return frame

    # --- Added methods to preserve existing logic and satisfy main.py ---
    def resize_for_display(self, frame):
        """Optionally downscale frame for display based on Config flags.
        Respects AUTO_RESIZE_DISPLAY, MAX_DISPLAY_WIDTH, MAX_DISPLAY_HEIGHT if present.
        """
        if not getattr(self.config, "AUTO_RESIZE_DISPLAY", True):
            return frame
        h, w = frame.shape[:2]
        max_w = getattr(self.config, "MAX_DISPLAY_WIDTH", 1200)
        max_h = getattr(self.config, "MAX_DISPLAY_HEIGHT", 800)
        # downscale only
        scale = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
        if scale < 1.0:
            new_size = (int(w * scale), int(h * scale))
            return cv2.resize(frame, new_size)
        return frame

    def display_frame(self, frame, window_name="License Plate Detection System"):
        """Show a frame and return the pressed key (int). Safe in headless builds."""
        try:
            disp = self.resize_for_display(frame)
            cv2.imshow(window_name, disp)
            # Return last key (8-bit)
            return cv2.waitKey(1) & 0xFF
        except cv2.error as e:
            # Gracefully handle OpenCV without HighGUI support
            msg = str(e).lower()
            if "the function is not implemented" in msg or "highgui" in msg:
                # behave as if no key was pressed
                return 255
            raise
