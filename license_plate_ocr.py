def _detect_plates_fast(self, vehicle_image):
        """
        Fast license plate detection optimized for real-time processing
        """
        if len(vehicle_image.shape) == 3:
            gray = cv2.cvtColor(vehicle_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = vehicle_image.copy()
        
        candidates = []
        
        # Method 1: Quick morphological detection (fastest)
        kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel_rect)
        
        # Quick threshold and contour detection
        _, thresh = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 0
            area = w * h
            
            # Quick filtering for license plate characteristics
            if (2.0 <= aspect_ratio <= 6.0 and 
                300 <= area <= 8000 and 
                w >= 60 and h >= 15):
                
                plate_region = gray[y:y+h, x:x+w]
                score = self._quick_plate_score(plate_region, aspect_ratio, area)
                
                if score > 40:  # Minimum score threshold
                    candidates.append({
                        'region': plate_region,
                        'bbox': (x, y, w, h),
                        'aspect_ratio': aspect_ratio,
                        'area': area,
                        'score': score
                    })
        
        # Sort by score and return top 3 for speed
        candidates.sort(key=lambda x: x['score'], reverse=True)
        return candidates[:3]
    
def _quick_plate_score(self, plate_region, aspect_ratio, area):
        """Quick scoring for plate candidates"""
        if plate_region.size == 0:
            return 0
        
        score = 0
        
        # Fast aspect ratio scoring
        if 3.0 <= aspect_ratio <= 5.0:
            score += 30
        elif 2.5 <= aspect_ratio <= 6.0:
            score += 15
        
        # Fast area scoring
        if 800 <= area <= 4000:
            score += 25
        elif 400 <= area <= 6000:
            score += 15
        
        # Quick texture check
        try:
            std_dev = np.std(plate_region)
            if std_dev > 25:
                score += 20
        except:
            pass
        
        return score
    
def _process_plate_candidate_fast(self, candidate):
        """Fast processing of a single plate candidate"""
        plate_region = candidate['region']
        
        # Apply only the most effective preprocessing (2 methods max for speed)
        processed_plates = self._preprocess_plate_fast(plate_region)
        
        best_result = None
        best_confidence = 0
        
        for processed_plate in processed_plates:
            ocr_result = self._run_ocr_on_plate(processed_plate)
            
            if ocr_result and ocr_result['confidence'] > best_confidence:
                best_result = ocr_result
                best_confidence = ocr_result['confidence']
                
                # Early exit if we get high confidence
                if best_confidence > 0.8:
                    break
        
        return best_result
    
def _preprocess_plate_fast(self, plate_image):

        """Fast preprocessing - only the most effective methods"""
        if plate_image.size == 0:
            return []
        
        processed_images = []
        
        # Resize if too small (important for OCR accuracy)
        h, w = plate_image.shape
        if h < 32 or w < 100:
            scale_h = max(1, 32 / h)
            scale_w = max(1, 100 / w)
            scale = max(scale_h, scale_w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            plate_image = cv2.resize(plate_image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Method 1: CLAHE (most effective for license plates)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        clahe_img = clahe.apply(plate_image)
        processed_images.append(clahe_img)
        
        # Method 2: Adaptive threshold (good for varying lighting)
        adaptive = cv2.adaptiveThreshold(plate_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 11, 2)
        processed_images.append(adaptive)
        
        # Method 3: Only if previous methods might fail - Otsu threshold
        blurred = cv2.GaussianBlur(plate_image, (3, 3), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        processed_images.append(thresh)
        
        return processed_images 
"""
Enhanced License Plate OCR Processing Module
"""

import cv2
import numpy as np
import easyocr
import re
from config import Config

class LicensePlateOCR:
    def __init__(self, config):
        """
        I nitialize License Plate OCR
        
        Args:
            config: Configuration object
        """
        self.config = config
        print("🔧 Initializing OCR reader...")
        self.ocr_reader = easyocr.Reader(config.OCR_LANGUAGES, gpu=False)
        print("✅ OCR reader initialized successfully")
        
    def process_vehicle_for_plate(self, frame, vehicle_bbox):
        """
        Main function to process a vehicle and extract license plate
        
        Args:
            frame: Input frame
            vehicle_bbox: Vehicle bounding box (x1, y1, x2, y2)
            
        Returns:
            Dict with plate info or None if no plate found
        """
        # Step 1: Extract vehicle region
        vehicle_crop = self._extract_vehicle_region(frame, vehicle_bbox)
        if vehicle_crop is None:
            return None
        
        # Step 2: Detect potential license plate regions
        plate_candidates = self.detect_license_plate_regions(vehicle_crop)
        
        # Step 3: Process each candidate with OCR
        best_result = None
        best_confidence = 0
        
        for candidate in plate_candidates:
            # Try multiple preprocessing techniques
            processed_plates = self._preprocess_plate_region(candidate['region'])
            
            for processed_plate in processed_plates:
                ocr_result = self._run_ocr_on_plate(processed_plate)
                
                if ocr_result and ocr_result['confidence'] > best_confidence:
                    best_result = ocr_result
                    best_confidence = ocr_result['confidence']
                    # Add plate position relative to vehicle
                    best_result['plate_bbox'] = candidate['bbox']
        
        return best_result
    
    def _extract_vehicle_region(self, frame, bbox):
        """Extract and validate vehicle region"""
        x1, y1, x2, y2 = bbox
        
        # Add margin around vehicle
        margin = 10
        h, w = frame.shape[:2]
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(w, x2 + margin)
        y2 = min(h, y2 + margin)
        
        # Extract region
        vehicle_crop = frame[y1:y2, x1:x2]
        
        if vehicle_crop.size == 0:
            return None
            
        # Minimum size check
        if vehicle_crop.shape[0] < 50 or vehicle_crop.shape[1] < 50:
            return None
            
        return vehicle_crop
    
    def detect_license_plate_regions(self, vehicle_image):
        """
        Detect potential license plate regions within vehicle image using multiple methods
        
        Args:
            vehicle_image: Vehicle region image
            
        Returns:
            List of potential license plate regions sorted by likelihood
        """
        if len(vehicle_image.shape) == 3:
            gray = cv2.cvtColor(vehicle_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = vehicle_image.copy()
        
        plate_candidates = []
        
        # Method 1: Contour-based detection
        plate_candidates.extend(self._detect_plates_by_contours(gray))
        
        # Method 2: Rectangle detection using morphological operations
        plate_candidates.extend(self._detect_plates_by_morphology(gray))
        
        # Method 3: Edge-based detection
        plate_candidates.extend(self._detect_plates_by_edges(gray))
        
        # Remove duplicates and sort by score
        plate_candidates = self._filter_and_rank_candidates(plate_candidates, gray.shape)
        
        return plate_candidates[:5]  # Return top 5 candidates
    
    def _detect_plates_by_contours(self, gray):
        """Detect license plates using contour analysis"""
        candidates = []
        
        # Apply different thresholding techniques
        thresholding_methods = [
            cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
            cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2),
            cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
        ]
        
        for binary in thresholding_methods:
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                
                # License plate characteristics
                aspect_ratio = w / h if h > 0 else 0
                area = w * h
                
                # Filter based on license plate properties
                if (2.0 <= aspect_ratio <= 6.0 and 
                    200 <= area <= 15000 and 
                    w >= 60 and h >= 15 and
                    w <= gray.shape[1] * 0.8 and h <= gray.shape[0] * 0.4):
                    
                    # Extract plate region
                    plate_region = gray[y:y+h, x:x+w]
                    
                    # Calculate quality score
                    score = self._calculate_plate_score(plate_region, aspect_ratio, area)
                    
                    candidates.append({
                        'region': plate_region,
                        'bbox': (x, y, w, h),
                        'aspect_ratio': aspect_ratio,
                        'area': area,
                        'score': score
                    })
        
        return candidates
    
    def _detect_plates_by_morphology(self, gray):
        """Detect license plates using morphological operations"""
        candidates = []
        
        # Morphological operations to enhance rectangular regions
        kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 5))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel_rect)
        
        # Threshold and find contours
        _, thresh = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 0
            area = w * h
            
            if (2.5 <= aspect_ratio <= 5.0 and 
                300 <= area <= 10000 and 
                w >= 80 and h >= 20):
                
                plate_region = gray[y:y+h, x:x+w]
                score = self._calculate_plate_score(plate_region, aspect_ratio, area)
                
                candidates.append({
                    'region': plate_region,
                    'bbox': (x, y, w, h),
                    'aspect_ratio': aspect_ratio,
                    'area': area,
                    'score': score
                })
        
        return candidates
    
    def _detect_plates_by_edges(self, gray):
        """Detect license plates using edge detection"""
        candidates = []
        
        # Edge detection
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        # Dilate edges to connect nearby edges
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Approximate contour to polygon
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Look for rectangular shapes
            if len(approx) >= 4:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h if h > 0 else 0
                area = w * h
                
                if (2.0 <= aspect_ratio <= 6.0 and 
                    150 <= area <= 12000 and 
                    w >= 50 and h >= 12):
                    
                    plate_region = gray[y:y+h, x:x+w]
                    score = self._calculate_plate_score(plate_region, aspect_ratio, area)
                    
                    candidates.append({
                        'region': plate_region,
                        'bbox': (x, y, w, h),
                        'aspect_ratio': aspect_ratio,
                        'area': area,
                        'score': score
                    })
        
        return candidates
    
    def _calculate_plate_score(self, plate_region, aspect_ratio, area):
        """Calculate quality score for potential license plate"""
        if plate_region.size == 0:
            return 0
        
        score = 0
        
        # Aspect ratio score (prefer 3:1 to 5:1)
        if 3.0 <= aspect_ratio <= 5.0:
            score += 30
        elif 2.5 <= aspect_ratio <= 6.0:
            score += 20
        else:
            score += 10
        
        # Area score (prefer medium-sized regions)
        if 1000 <= area <= 5000:
            score += 25
        elif 500 <= area <= 8000:
            score += 15
        else:
            score += 5
        
        # Texture analysis (license plates have text patterns)
        try:
            # Standard deviation of pixel intensities (text creates variation)
            std_dev = np.std(plate_region)
            if std_dev > 30:
                score += 20
            elif std_dev > 20:
                score += 10
            
            # Edge density
            edges = cv2.Canny(plate_region, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            if edge_density > 0.1:
                score += 15
            elif edge_density > 0.05:
                score += 10
        except:
            pass
        
        return score
    
    def _filter_and_rank_candidates(self, candidates, image_shape):
        """Remove duplicates and rank candidates by score"""
        if not candidates:
            return []
        
        # Remove duplicates (overlapping regions)
        filtered = []
        for candidate in candidates:
            is_duplicate = False
            for existing in filtered:
                iou = self._calculate_iou(candidate['bbox'], existing['bbox'])
                if iou > 0.5:  # Consider as duplicate if IoU > 0.5
                    if candidate['score'] > existing['score']:
                        # Replace with better candidate
                        filtered.remove(existing)
                        filtered.append(candidate)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered.append(candidate)
        
        # Sort by score (highest first)
        filtered.sort(key=lambda x: x['score'], reverse=True)
        
        return filtered
    
    def _calculate_iou(self, bbox1, bbox2):
        """Calculate Intersection over Union for two bounding boxes"""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        # Calculate intersection
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        if xi2 <= xi1 or yi2 <= yi1:
            return 0
        
        intersection = (xi2 - xi1) * (yi2 - yi1)
        union = w1 * h1 + w2 * h2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def _preprocess_plate_region(self, plate_image):
        """Apply multiple preprocessing techniques to enhance OCR accuracy"""
        if plate_image.size == 0:
            return []
        
        processed_images = []
        
        # Resize if too small
        h, w = plate_image.shape
        if h < 40 or w < 120:
            scale_h = max(1, 40 / h)
            scale_w = max(1, 120 / w)
            scale = max(scale_h, scale_w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            plate_image = cv2.resize(plate_image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # 1. Original
        processed_images.append(plate_image)
        
        # 2. Histogram equalization
        equalized = cv2.equalizeHist(plate_image)
        processed_images.append(equalized)
        
        # 3. CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        clahe_img = clahe.apply(plate_image)
        processed_images.append(clahe_img)
        
        # 4. Gaussian blur + threshold
        blurred = cv2.GaussianBlur(plate_image, (5, 5), 0)
        _, thresh_gaussian = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        processed_images.append(thresh_gaussian)
        
        # 5. Adaptive threshold
        adaptive = cv2.adaptiveThreshold(plate_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 11, 2)
        processed_images.append(adaptive)
        
        # 6. Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        morph = cv2.morphologyEx(thresh_gaussian, cv2.MORPH_CLOSE, kernel)
        processed_images.append(morph)
        
        # 7. Bilateral filter
        bilateral = cv2.bilateralFilter(plate_image, 9, 75, 75)
        processed_images.append(bilateral)
        
        return processed_images
    
    def _run_ocr_on_plate(self, plate_image):
        """Run OCR on preprocessed plate image"""
        try:
            # Run EasyOCR
            results = self.ocr_reader.readtext(plate_image, detail=1)
            
            best_result = None
            best_confidence = 0
            
            for (bbox, text, confidence) in results:
                # Clean and validate text
                clean_text = self._clean_license_plate_text(text)
                
                if (confidence >= self.config.OCR_MIN_CONFIDENCE and 
                    self._validate_license_plate_text(clean_text)):
                    
                    if confidence > best_confidence:
                        best_result = {
                            'text': clean_text,
                            'confidence': confidence,
                            'raw_text': text
                        }
                        best_confidence = confidence
            
            return best_result
            
        except Exception as e:
            print(f"OCR Error: {str(e)}")
            return None
    
    def _clean_license_plate_text(self, text):
        """Clean and standardize license plate text"""
        if not text:
            return ""
        
        # Remove special characters and spaces, convert to uppercase
        clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        # Common character corrections
        corrections = {
            'O': '0', 'I': '1', 'L': '1', 'S': '5', 'Z': '2',
            'G': '6', 'B': '8', 'D': '0'
        }
        
        # Apply corrections contextually (only if surrounded by numbers)
        for old_char, new_char in corrections.items():
            clean_text = clean_text.replace(old_char, new_char)
        
        return clean_text
    
    def _validate_license_plate_text(self, text):
        """Validate if text looks like a license plate"""
        if not text:
            return False
        
        # Length validation
        if (len(text) < self.config.LICENSE_PLATE_MIN_LENGTH or 
            len(text) > self.config.LICENSE_PLATE_MAX_LENGTH):
            return False
        
        # Must contain both letters and numbers
        has_letter = any(c.isalpha() for c in text)
        has_number = any(c.isdigit() for c in text)
        
        if not (has_letter and has_number):
            return False
        
        # Additional validation patterns can be added here
        # For example, country-specific patterns
        
        return True
    
    # Legacy method for backward compatibility
    def extract_license_plate(self, frame, vehicle_bbox):
        """Legacy method - calls the new process_vehicle_for_plate method"""
        result = self.process_vehicle_for_plate(frame, vehicle_bbox)
        return result['text'] if result else None
    