#!/usr/bin/env python3
"""
Safety Squad - Women Harassment Detection System
A comprehensive Flask dashboard with AI-powered harassment detection
"""

from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from flask_socketio import SocketIO, emit
import json
import os
from datetime import datetime
import base64
from io import BytesIO
from PIL import Image
import cv2
import numpy as np

# Try to import ML libraries with error handling
try:
    import tensorflow as tf
    from transformers import pipeline
    import mediapipe as mp
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.preprocessing import image
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    import numpy as np
    from PIL import Image
    ML_AVAILABLE = True
    print("ML libraries loaded successfully")
except ImportError as e:
    print(f"Warning: Some ML libraries not available: {e}")
    ML_AVAILABLE = False

import threading
import time
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

app = Flask(__name__)
app.config['SECRET_KEY'] = 'safety-squad-hackathon-2024'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
socketio = SocketIO(app, cors_allowed_origins="*")

# Fix TensorFlow temporary directory issue
os.environ['TMPDIR'] = os.path.join(os.getcwd(), 'tmp')
os.makedirs(os.environ['TMPDIR'], exist_ok=True)

# Ensure uploads directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Database setup
DATABASE = 'safety_squad.db'

def init_db():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            mobile TEXT UNIQUE NOT NULL,
            email TEXT,
            password_hash TEXT NOT NULL,
            emergency_contact TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            type TEXT NOT NULL,
            severity TEXT NOT NULL,
            description TEXT,
            location TEXT,
            status TEXT DEFAULT 'reported',
            confidence REAL DEFAULT 0.0,
            harassment_detected BOOLEAN DEFAULT FALSE,
            auto_detected BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS files (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            incident_id INTEGER,
            filename TEXT NOT NULL,
            original_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (incident_id) REFERENCES incidents (id)
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS analysis_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            incident_id INTEGER,
            patterns TEXT,
            behaviors TEXT,
            analysis_data TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (incident_id) REFERENCES incidents (id)
        )
    ''')
    
    conn.commit()
    conn.close()

init_db()

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

# Initialize AI models
try:
    sentiment_analyzer = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")
    text_classifier = pipeline("text-classification", model="unitary/toxic-bert")
except:
    print("Warning: AI models not loaded. Using fallback detection.")

class PythonFaceAnalyzer:
    def __init__(self):
        if not ML_AVAILABLE:
            print("ML libraries not available, skipping face analyzer initialization")
            return
            
        # Initialize MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize face mesh and pose detection for multiple people
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=5,  # Track up to 5 faces
            refine_landmarks=True,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )
        
        # Load MobileNetV2 for image classification
        try:
            self.mobilenet = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        except:
            self.mobilenet = None
            print("Warning: MobileNetV2 not loaded")
        
        # Detection thresholds - More sensitive for distress signs
        self.thresholds = {
            'fear': 0.3,  # Much lower threshold for fear detection
            'anger': 0.4,  # Lower threshold for anger detection
            'surprise': 0.3,  # Much lower threshold for surprise detection
            'disgust': 0.3,  # Lower threshold for disgust detection
            'sadness': 0.3,  # Lower threshold for sadness detection
            'mouth_open': 0.4,  # Lower threshold for mouth openness
            'eye_wideness': 0.4,  # Lower threshold for eye wideness
            'arms_raised': 0.6,  # Keep aggressive gestures higher
            'aggressive_stance': 0.6,
            'pointing_gesture': 0.7,
            'invasion_of_space': 0.6,
            'blocking_movements': 0.6,
            'threatening_poses': 0.6,
            'turning_away': 0.3,  # Lower threshold for turning away
            'panic_indicators': 0.3  # Lower threshold for panic indicators
        }
        
        print("Python Face Analyzer initialized successfully")

    def analyze_video_frame(self, frame_data):
        """Analyze a single video frame for harassment indicators"""
        try:
            # Convert base64 to image
            if ',' in frame_data:
                frame_data = frame_data.split(',')[1]
            
            image_bytes = base64.b64decode(frame_data)
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return {"error": "Failed to decode image"}
            
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe Face Mesh
            face_results = self.face_mesh.process(rgb_image)
            pose_results = self.pose.process(rgb_image)
            
            print(f"Face results: {face_results.multi_face_landmarks is not None}")
            print(f"Pose results: {pose_results.pose_landmarks is not None}")
            
            # Initialize results for multi-person tracking
            results = {
                "people_detected": 0,
                "people": [],
                "overall_threat_level": "LOW",
                "overall_confidence": 0.0,
                "total_harassment_indicators": []
            }
            
            # Track multiple faces
            if face_results.multi_face_landmarks:
                results["people_detected"] = len(face_results.multi_face_landmarks)
                
                for i, face_landmarks in enumerate(face_results.multi_face_landmarks):
                    person = {
                        "person_id": i + 1,
                        "face_detected": True,
                        "facial_expressions": self.analyze_facial_expressions(face_landmarks.landmark),
                        "harassment_indicators": [],
                        "confidence": 0.0,
                        "threat_level": "LOW"
                    }
                    
                    # Check facial expressions for harassment indicators
                    for expression, score in person["facial_expressions"].items():
                        if score > self.thresholds.get(expression, 0.5):
                            person["harassment_indicators"].append(expression)
                            person["confidence"] = max(person["confidence"], score)
                    
                    # Determine person's threat level
                    if person["confidence"] > 0.8:
                        person["threat_level"] = "HIGH"
                    elif person["confidence"] > 0.5:
                        person["threat_level"] = "MEDIUM"
                    
                    results["people"].append(person)
            
            # Track multiple poses (MediaPipe Pose only supports one person at a time)
            if pose_results.pose_landmarks:
                pose_landmarks = pose_results.pose_landmarks.landmark
                body_language = self.analyze_body_language(pose_landmarks)
                
                # If we have people detected, add body language to the first person
                if results["people"]:
                    results["people"][0]["body_language"] = body_language
                    results["people"][0]["pose_detected"] = True
                    
                    # Check body language for harassment indicators
                    for behavior, score in body_language.items():
                        if score > self.thresholds.get(behavior, 0.5):
                            results["people"][0]["harassment_indicators"].append(behavior)
                            results["people"][0]["confidence"] = max(results["people"][0]["confidence"], score)
                    
                    # Update threat level based on body language
                    if results["people"][0]["confidence"] > 0.8:
                        results["people"][0]["threat_level"] = "HIGH"
                    elif results["people"][0]["confidence"] > 0.5:
                        results["people"][0]["threat_level"] = "MEDIUM"
                else:
                    # No faces detected, but pose detected - create a person entry
                    person = {
                        "person_id": 1,
                        "face_detected": False,
                        "pose_detected": True,
                        "body_language": body_language,
                        "facial_expressions": {},
                        "harassment_indicators": [],
                        "confidence": 0.0,
                        "threat_level": "LOW"
                    }
                    
                    # Check body language for harassment indicators
                    for behavior, score in body_language.items():
                        if score > self.thresholds.get(behavior, 0.5):
                            person["harassment_indicators"].append(behavior)
                            person["confidence"] = max(person["confidence"], score)
                    
                    # Determine threat level
                    if person["confidence"] > 0.8:
                        person["threat_level"] = "HIGH"
                    elif person["confidence"] > 0.5:
                        person["threat_level"] = "MEDIUM"
                    
                    results["people"].append(person)
                    results["people_detected"] = 1
            
            # Calculate overall threat assessment
            all_confidence_scores = []
            all_harassment_indicators = []
            threat_levels = []
            
            for person in results["people"]:
                if person["harassment_indicators"]:
                    all_harassment_indicators.extend(person["harassment_indicators"])
                    all_confidence_scores.append(person["confidence"])
                    threat_levels.append(person["threat_level"])
            
            results["total_harassment_indicators"] = list(set(all_harassment_indicators))  # Remove duplicates
            
            # Calculate overall confidence
            if all_confidence_scores:
                results["overall_confidence"] = max(all_confidence_scores)  # Use highest confidence
            
            # Determine overall threat level
            if "HIGH" in threat_levels:
                results["overall_threat_level"] = "HIGH"
            elif "MEDIUM" in threat_levels:
                results["overall_threat_level"] = "MEDIUM"
            else:
                results["overall_threat_level"] = "LOW"
            
            return results
            
        except Exception as e:
            return {"error": f"Analysis failed: {str(e)}"}

    def analyze_facial_expressions(self, landmarks):
        """Analyze facial expressions using MediaPipe landmarks"""
        if not landmarks:
            return {}
        
        # Extract key facial landmarks
        expressions = {
            'fear': self._calculate_fear_expression(landmarks),
            'anger': self._calculate_anger_expression(landmarks),
            'surprise': self._calculate_surprise_expression(landmarks),
            'disgust': self._calculate_disgust_expression(landmarks),
            'sadness': self._calculate_sadness_expression(landmarks),
            'mouth_open': self._calculate_mouth_openness(landmarks),
            'eye_wideness': self._calculate_eye_wideness(landmarks),
            'turning_away': self._calculate_turning_away(landmarks),
            'panic_indicators': self._calculate_panic_indicators(landmarks)
        }
        
        return expressions

    def analyze_body_language(self, landmarks):
        """Analyze body language using MediaPipe pose landmarks"""
        if not landmarks:
            return {}
        
        body_language = {
            'arms_raised': self._calculate_arms_raised(landmarks),
            'aggressive_stance': self._calculate_aggressive_stance(landmarks),
            'defensive_posture': self._calculate_defensive_posture(landmarks),
            'invasion_of_space': self._calculate_invasion_of_space(landmarks),
            'pointing_gesture': self._calculate_pointing_gesture(landmarks),
            'blocking_movements': self._calculate_blocking_movements(landmarks),
            'threatening_poses': self._calculate_threatening_poses(landmarks)
        }
        
        return body_language

    def _calculate_fear_expression(self, landmarks):
        """Calculate fear expression score with improved sensitivity"""
        try:
            # Eyebrow height (fear raises eyebrows)
            eyebrow_height = abs(landmarks[10].y - landmarks[151].y)
            
            # Eye height (fear opens eyes wider)
            left_eye_height = abs(landmarks[159].y - landmarks[145].y)
            right_eye_height = abs(landmarks[386].y - landmarks[374].y)
            eye_height = (left_eye_height + right_eye_height) / 2
            
            # Mouth openness (fear can cause mouth to open)
            mouth_openness = self._calculate_mouth_openness(landmarks)
            
            # Eye wideness (fear widens eyes)
            eye_wideness = self._calculate_eye_wideness(landmarks)
            
            # Cheek tension (fear causes facial tension)
            cheek_tension = abs(landmarks[116].y - landmarks[345].y)
            
            # More sensitive thresholds for fear detection
            fear_indicators = [
                1 if eyebrow_height > 0.02 else 0,      # Lowered threshold
                1 if eye_height > 0.015 else 0,         # Lowered threshold
                1 if mouth_openness > 0.01 else 0,      # Lowered threshold
                1 if eye_wideness > 0.04 else 0,         # Lowered threshold
                1 if cheek_tension > 0.01 else 0        # Lowered threshold
            ]
            
            # Count how many indicators are present
            indicator_count = sum(fear_indicators)
            
            # If at least 2 indicators are present, calculate fear score
            if indicator_count >= 2:
                # Calculate weighted score based on all indicators
                fear_score = (eyebrow_height * 2.0 + 
                            eye_height * 2.0 + 
                            mouth_openness * 1.5 + 
                            eye_wideness * 2.0 + 
                            cheek_tension * 1.0) / 8.5
                
                # Apply multiplier based on number of indicators
                multiplier = 1.0 + (indicator_count - 2) * 0.3
                fear_score *= multiplier
                
                return min(1.0, fear_score)
            else:
                return 0.0
                
        except Exception as e:
            print(f"Error calculating fear expression: {e}")
            return 0.0

    def _calculate_mouth_openness(self, landmarks):
        """Calculate mouth openness using multiple landmarks"""
        # Upper lip landmarks
        upper_lip_top = landmarks[13]
        upper_lip_bottom = landmarks[12]
        
        # Lower lip landmarks
        lower_lip_top = landmarks[14]
        lower_lip_bottom = landmarks[15]
        
        # Calculate vertical distance between upper and lower lips
        mouth_openness1 = abs(upper_lip_bottom.y - lower_lip_top.y)
        mouth_openness2 = abs(upper_lip_top.y - lower_lip_top.y)
        
        # Use the maximum for better accuracy
        return max(mouth_openness1, mouth_openness2)

    def _calculate_eye_wideness(self, landmarks):
        """Calculate eye wideness using eye corner landmarks"""
        # Left eye corners
        left_eye_left = landmarks[33]
        left_eye_right = landmarks[133]
        
        # Right eye corners
        right_eye_left = landmarks[362]
        right_eye_right = landmarks[263]
        
        # Calculate eye widths
        left_eye_width = abs(left_eye_left.x - left_eye_right.x)
        right_eye_width = abs(right_eye_left.x - right_eye_right.x)
        
        return (left_eye_width + right_eye_width) / 2

    def _calculate_arms_raised(self, landmarks):
        """Calculate if arms are raised"""
        # Shoulder and wrist landmarks
        left_shoulder = landmarks[11]
        left_wrist = landmarks[15]
        right_shoulder = landmarks[12]
        right_wrist = landmarks[16]
        
        # Check if wrists are above shoulders
        left_raised = left_wrist.y < left_shoulder.y
        right_raised = right_wrist.y < right_shoulder.y
        
        # Calculate arm height difference
        left_height = left_shoulder.y - left_wrist.y
        right_height = right_shoulder.y - right_wrist.y
        
        # Only consider significant raises
        left_significant = left_raised and left_height > 0.1
        right_significant = right_raised and right_height > 0.1
        
        return (1 if left_significant else 0) + (1 if right_significant else 0)

    def _calculate_anger_expression(self, landmarks):
        """Calculate anger expression score with improved sensitivity"""
        try:
            # Brow furrow (anger causes brow furrowing)
            brow_furrow = abs(landmarks[9].y - landmarks[10].y)
            
            # Mouth tension (anger causes mouth tension)
            mouth_tension = abs(landmarks[12].y - landmarks[15].y)
            
            # Jaw tension (anger causes jaw clenching)
            jaw_tension = abs(landmarks[175].y - landmarks[199].y)
            
            # Eye narrowing (anger narrows eyes)
            left_eye_height = abs(landmarks[159].y - landmarks[145].y)
            right_eye_height = abs(landmarks[386].y - landmarks[374].y)
            eye_height = (left_eye_height + right_eye_height) / 2
            
            # Nostril flaring (anger can cause nostril flaring)
            left_nostril = landmarks[174]
            right_nostril = landmarks[398]
            nostril_width = abs(right_nostril.x - left_nostril.x)
            
            # More sensitive thresholds for anger detection
            anger_indicators = [
                1 if brow_furrow > 0.01 else 0,      # Lowered threshold
                1 if mouth_tension > 0.005 else 0,   # Lowered threshold
                1 if jaw_tension > 0.01 else 0,      # Lowered threshold
                1 if eye_height < 0.02 else 0,       # Eyes narrowed
                1 if nostril_width > 0.01 else 0     # Nostrils flared
            ]
            
            # Count how many indicators are present
            indicator_count = sum(anger_indicators)
            
            # If at least 2 indicators are present, calculate anger score
            if indicator_count >= 2:
                # Calculate weighted score
                anger_score = (brow_furrow * 3.0 + 
                             mouth_tension * 2.0 + 
                             jaw_tension * 2.0 + 
                             (0.02 - eye_height) * 2.0 +  # Inverted for narrowing
                             nostril_width * 1.0) / 10.0
                
                # Apply multiplier based on number of indicators
                multiplier = 1.0 + (indicator_count - 2) * 0.3
                anger_score *= multiplier
                
                return min(1.0, anger_score)
            else:
                return 0.0
                
        except Exception as e:
            print(f"Error calculating anger expression: {e}")
            return 0.0

    def _calculate_surprise_expression(self, landmarks):
        """Calculate surprise expression score with improved sensitivity"""
        try:
            # Eye wideness (surprise widens eyes)
            eye_wideness = self._calculate_eye_wideness(landmarks)
            
            # Eyebrow height (surprise raises eyebrows)
            eyebrow_height = abs(landmarks[10].y - landmarks[151].y)
            
            # Mouth openness (surprise opens mouth)
            mouth_openness = self._calculate_mouth_openness(landmarks)
            
            # Eye height (surprise opens eyes wider)
            left_eye_height = abs(landmarks[159].y - landmarks[145].y)
            right_eye_height = abs(landmarks[386].y - landmarks[374].y)
            eye_height = (left_eye_height + right_eye_height) / 2
            
            # More sensitive thresholds for surprise detection
            surprise_indicators = [
                1 if eye_wideness > 0.04 else 0,      # Lowered threshold
                1 if eyebrow_height > 0.02 else 0,    # Lowered threshold
                1 if mouth_openness > 0.01 else 0,    # Lowered threshold
                1 if eye_height > 0.015 else 0        # Lowered threshold
            ]
            
            # Count how many indicators are present
            indicator_count = sum(surprise_indicators)
            
            # If at least 2 indicators are present, calculate surprise score
            if indicator_count >= 2:
                # Calculate weighted score
                surprise_score = (eye_wideness * 2.0 + 
                                eyebrow_height * 2.0 + 
                                mouth_openness * 1.5 + 
                                eye_height * 2.0) / 7.5
                
                # Apply multiplier based on number of indicators
                multiplier = 1.0 + (indicator_count - 2) * 0.3
                surprise_score *= multiplier
                
                return min(1.0, surprise_score)
            else:
                return 0.0
                
        except Exception as e:
            print(f"Error calculating surprise expression: {e}")
            return 0.0

    def _calculate_disgust_expression(self, landmarks):
        """Calculate disgust expression score"""
        # Nose wrinkle
        nose_wrinkle = abs(landmarks[1].y - landmarks[2].y)
        
        # Upper lip raise
        upper_lip_raise = abs(landmarks[13].y - landmarks[12].y)
        
        return min(1, (nose_wrinkle + upper_lip_raise) / 2) if nose_wrinkle > 0.01 else 0

    def _calculate_sadness_expression(self, landmarks):
        """Calculate sadness expression score with improved sensitivity"""
        try:
            # Mouth corners down (sadness causes mouth corners to droop)
            mouth_corners_down = abs(landmarks[61].y - landmarks[84].y)
            
            # Eye droop (sadness causes eyes to droop)
            left_eye_droop = abs(landmarks[159].y - landmarks[145].y)
            right_eye_droop = abs(landmarks[386].y - landmarks[374].y)
            eye_droop = (left_eye_droop + right_eye_droop) / 2
            
            # Eyebrow inner corners raised (sadness raises inner eyebrows)
            left_inner_eyebrow = landmarks[70]
            right_inner_eyebrow = landmarks[300]
            left_eye_inner = landmarks[33]
            right_eye_inner = landmarks[362]
            
            left_eyebrow_raise = left_eye_inner.y - left_inner_eyebrow.y
            right_eyebrow_raise = right_eye_inner.y - right_inner_eyebrow.y
            eyebrow_raise = (left_eyebrow_raise + right_eyebrow_raise) / 2
            
            # More sensitive thresholds for sadness detection
            sadness_indicators = [
                1 if mouth_corners_down > 0.005 else 0,  # Lowered threshold
                1 if eye_droop > 0.01 else 0,            # Lowered threshold
                1 if eyebrow_raise > 0.01 else 0         # Lowered threshold
            ]
            
            # Count how many indicators are present
            indicator_count = sum(sadness_indicators)
            
            # If at least 2 indicators are present, calculate sadness score
            if indicator_count >= 2:
                # Calculate weighted score
                sadness_score = (mouth_corners_down * 3.0 + 
                               eye_droop * 2.0 + 
                               eyebrow_raise * 2.0) / 7.0
                
                # Apply multiplier based on number of indicators
                multiplier = 1.0 + (indicator_count - 2) * 0.3
                sadness_score *= multiplier
                
                return min(1.0, sadness_score)
            else:
                return 0.0
                
        except Exception as e:
            print(f"Error calculating sadness expression: {e}")
            return 0.0

    def _calculate_turning_away(self, landmarks):
        """Calculate if person is turning away"""
        # Face orientation
        nose_tip = landmarks[1]
        left_eye = landmarks[33]
        right_eye = landmarks[362]
        
        # Calculate face angle
        face_angle = abs(left_eye.x - right_eye.x)
        
        return 1 if face_angle < 0.1 else 0

    def _calculate_panic_indicators(self, landmarks):
        """Calculate panic indicators with improved sensitivity"""
        try:
            # Get individual distress indicators
            fear = self._calculate_fear_expression(landmarks)
            surprise = self._calculate_surprise_expression(landmarks)
            eye_wideness = self._calculate_eye_wideness(landmarks)
            mouth_openness = self._calculate_mouth_openness(landmarks)
            turning_away = self._calculate_turning_away(landmarks)
            
            # Additional panic indicators
            # Rapid breathing (chest movement)
            chest_movement = abs(landmarks[11].y - landmarks[12].y)
            
            # Facial tension
            facial_tension = abs(landmarks[116].y - landmarks[345].y)
            
            # Combine all indicators with weighting
            panic_indicators = [
                fear * 2.0,              # Fear is primary panic indicator
                surprise * 1.5,           # Surprise is secondary
                eye_wideness * 1.0,       # Wide eyes
                mouth_openness * 1.0,     # Open mouth
                turning_away * 1.5,       # Turning away
                chest_movement * 0.5,     # Chest movement
                facial_tension * 0.5      # Facial tension
            ]
            
            # Calculate panic score as weighted average
            panic_score = sum(panic_indicators) / 8.0
            
            # Apply threshold - panic requires multiple indicators
            if panic_score > 0.2:  # Lower threshold for panic
                return min(1.0, panic_score * 1.5)  # Amplify if above threshold
            else:
                return panic_score
                
        except Exception as e:
            print(f"Error calculating panic indicators: {e}")
            return 0.0

    def _calculate_aggressive_stance(self, landmarks):
        """Calculate aggressive stance"""
        # Wide stance
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        stance_width = abs(left_hip.x - right_hip.x)
        
        # Forward lean
        nose = landmarks[1]
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2
        forward_lean = abs(nose.x - shoulder_center_x)
        
        return min(1, (stance_width + forward_lean) / 2) if stance_width > 0.15 else 0

    def _calculate_defensive_posture(self, landmarks):
        """Calculate defensive posture"""
        # Arms crossed
        left_wrist = landmarks[15]
        right_wrist = landmarks[16]
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        
        arms_crossed = abs(left_wrist.x - right_wrist.x) < 0.1
        
        return 1 if arms_crossed else 0

    def _calculate_invasion_of_space(self, landmarks):
        """Calculate invasion of space"""
        # Forward lean
        nose = landmarks[1]
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2
        forward_lean = abs(nose.x - shoulder_center_x)
        
        # Arms extended
        left_elbow = landmarks[13]
        left_wrist = landmarks[15]
        right_elbow = landmarks[14]
        right_wrist = landmarks[16]
        
        left_extension = abs(left_wrist.x - left_elbow.x)
        right_extension = abs(right_wrist.x - right_elbow.x)
        
        return min(1, (forward_lean + left_extension + right_extension) / 3) if forward_lean > 0.05 else 0

    def _calculate_pointing_gesture(self, landmarks):
        """Calculate pointing gesture with improved accuracy"""
        try:
            # Get key landmarks
            left_shoulder = landmarks[11]
            left_elbow = landmarks[13]
            left_wrist = landmarks[15]
            right_shoulder = landmarks[12]
            right_elbow = landmarks[14]
            right_wrist = landmarks[16]
            nose = landmarks[0]
            
            # Calculate arm extension (distance from shoulder to wrist)
            left_extension = ((left_wrist.x - left_shoulder.x)**2 + (left_wrist.y - left_shoulder.y)**2)**0.5
            right_extension = ((right_wrist.x - right_shoulder.x)**2 + (right_wrist.y - right_shoulder.y)**2)**0.5
            
            # Check if arm is extended forward (not just hanging)
            left_arm_extended = left_extension > 0.25 and left_wrist.y < left_shoulder.y
            right_arm_extended = right_extension > 0.25 and right_wrist.y < right_shoulder.y
            
            # Check if pointing direction is forward (toward camera)
            left_pointing_forward = left_wrist.x > left_shoulder.x and left_wrist.y < left_elbow.y
            right_pointing_forward = right_wrist.x < right_shoulder.x and right_wrist.y < right_elbow.y
            
            # Check if hand is positioned for pointing (not clenched or relaxed)
            left_hand_positioned = abs(left_wrist.y - left_elbow.y) > 0.05  # Hand is extended from elbow
            right_hand_positioned = abs(right_wrist.y - right_elbow.y) > 0.05
            
            # Calculate pointing score
            left_pointing_score = 0
            right_pointing_score = 0
            
            if left_arm_extended and left_pointing_forward and left_hand_positioned:
                left_pointing_score = min(1.0, left_extension * 2.0)
            
            if right_arm_extended and right_pointing_forward and right_hand_positioned:
                right_pointing_score = min(1.0, right_extension * 2.0)
            
            # Return the maximum pointing score
            return max(left_pointing_score, right_pointing_score)
            
        except Exception as e:
            print(f"Error calculating pointing gesture: {e}")
            return 0.0

    def _calculate_blocking_movements(self, landmarks):
        """Calculate blocking movements with improved accuracy"""
        try:
            # Get key landmarks
            left_wrist = landmarks[15]
            right_wrist = landmarks[16]
            left_elbow = landmarks[13]
            right_elbow = landmarks[14]
            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]
            nose = landmarks[0]
            
            # Calculate arms spread (but only if arms are actually raised)
            arms_spread = abs(left_wrist.x - right_wrist.x)
            
            # Check if arms are actually raised (not just hanging naturally)
            left_arm_raised = left_wrist.y < left_shoulder.y
            right_arm_raised = right_wrist.y < right_shoulder.y
            
            # Check if arms are positioned defensively (crossed or protecting body)
            left_defensive = left_elbow.y < left_shoulder.y and left_wrist.x < nose.x
            right_defensive = right_elbow.y < right_shoulder.y and right_wrist.x > nose.x
            
            # Check for crossed arms (classic defensive posture)
            arms_crossed = (left_wrist.x > nose.x and right_wrist.x < nose.x) or \
                          (left_wrist.x < nose.x and right_wrist.x > nose.x)
            
            # Check for hands near face/head (protective gesture)
            left_hand_near_face = abs(left_wrist.y - nose.y) < 0.1 and abs(left_wrist.x - nose.x) < 0.15
            right_hand_near_face = abs(right_wrist.y - nose.y) < 0.1 and abs(right_wrist.x - nose.x) < 0.15
            
            # Calculate blocking score based on multiple indicators
            blocking_indicators = [
                1 if arms_spread > 0.4 and (left_arm_raised or right_arm_raised) else 0,  # Arms spread wide AND raised
                1 if left_defensive and right_defensive else 0,  # Both arms defensive
                1 if arms_crossed else 0,  # Arms crossed
                1 if left_hand_near_face or right_hand_near_face else 0  # Hands protecting face
            ]
            
            # Count indicators
            indicator_count = sum(blocking_indicators)
            
            # Only consider it blocking if multiple indicators are present
            if indicator_count >= 2:
                # Calculate weighted score
                blocking_score = (
                    (arms_spread * 0.3 if arms_spread > 0.4 and (left_arm_raised or right_arm_raised) else 0) +
                    (0.4 if left_defensive and right_defensive else 0) +
                    (0.3 if arms_crossed else 0) +
                    (0.2 if left_hand_near_face or right_hand_near_face else 0)
                )
                
                # Apply multiplier based on number of indicators
                multiplier = 1.0 + (indicator_count - 2) * 0.2
                blocking_score *= multiplier
                
                return min(1.0, blocking_score)
            else:
                return 0.0
                
        except Exception as e:
            print(f"Error calculating blocking movements: {e}")
            return 0.0

    def _calculate_threatening_poses(self, landmarks):
        """Calculate threatening poses"""
        # Dominant stance
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        stance_width = abs(left_hip.x - right_hip.x)
        
        # Intimidating forward lean
        nose = landmarks[1]
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2
        forward_lean = abs(nose.x - shoulder_center_x)
        
        # Chest puffing
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        chest_width = abs(left_shoulder.x - right_shoulder.x)
        
        return min(1, (stance_width + forward_lean + chest_width) / 3) if stance_width > 0.15 else 0


class HarassmentDetector:
    def __init__(self):
        self.python_analyzer = PythonFaceAnalyzer() if ML_AVAILABLE else None
        
    def analyze_text(self, text):
        """Analyze text for harassment indicators"""
        if not ML_AVAILABLE:
            return self._fallback_text_analysis(text)
        
        try:
            # Use BERT for text classification
            result = text_classifier(text)
            
            # Extract harassment keywords
            harassment_keywords = [
                'harassment', 'abuse', 'threat', 'intimidate', 'stalking',
                'unwanted', 'inappropriate', 'offensive', 'disrespectful',
                'following', 'watching', 'touching', 'grabbing', 'groping'
            ]
            
            text_lower = text.lower()
            detected_keywords = [kw for kw in harassment_keywords if kw in text_lower]
            
            # Calculate confidence based on BERT result and keywords
            base_confidence = result[0]['score'] if result[0]['label'] == 'TOXIC' else 0.1
            keyword_boost = len(detected_keywords) * 0.1
            
            confidence = min(1.0, base_confidence + keyword_boost)
            
            return {
                'harassment_detected': confidence > 0.5,
                'confidence': confidence,
                'severity': 'high' if confidence > 0.8 else 'medium' if confidence > 0.5 else 'low',
                'detected_keywords': detected_keywords,
                'analysis': result[0] if result else None
            }
            
        except Exception as e:
            print(f"Text analysis error: {e}")
            return self._fallback_text_analysis(text)
    
    def analyze_image(self, image_data):
        """Analyze image for inappropriate content"""
        if not ML_AVAILABLE:
            return {'harassment_detected': False, 'confidence': 0.0, 'error': 'ML not available'}
        
        try:
            # Convert base64 to image
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            image_bytes = base64.b64decode(image_data)
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return {'harassment_detected': False, 'confidence': 0.0, 'error': 'Failed to decode image'}
            
            # Resize image for MobileNetV2
            resized_image = cv2.resize(image, (224, 224))
            img_array = np.expand_dims(resized_image, axis=0)
            img_array = preprocess_input(img_array)
            
            # Use MobileNetV2 for classification
            predictions = self.python_analyzer.mobilenet.predict(img_array)
            
            # Simple heuristic: if any prediction is high, flag as potentially inappropriate
            max_prediction = np.max(predictions)
            confidence = float(max_prediction)
            
            return {
                'harassment_detected': confidence > 0.7,
                'confidence': confidence,
                'severity': 'high' if confidence > 0.8 else 'medium' if confidence > 0.6 else 'low'
            }
            
        except Exception as e:
            return {'harassment_detected': False, 'confidence': 0.0, 'error': f'Image analysis failed: {str(e)}'}
    
    def analyze_video_frame(self, frame_data):
        """Analyze video frame using Python-based analysis"""
        if not ML_AVAILABLE or not self.python_analyzer:
            return {'harassment_detected': False, 'confidence': 0.0, 'error': 'ML not available'}
        
        return self.python_analyzer.analyze_video_frame(frame_data)
    
    def _fallback_text_analysis(self, text):
        """Fallback text analysis without ML"""
        harassment_keywords = [
            'harassment', 'abuse', 'threat', 'intimidate', 'stalking',
            'unwanted', 'inappropriate', 'offensive', 'disrespectful'
        ]
        
        text_lower = text.lower()
        detected_keywords = [kw for kw in harassment_keywords if kw in text_lower]
        
        confidence = len(detected_keywords) * 0.2
        
        return {
            'harassment_detected': confidence > 0.3,
            'confidence': min(1.0, confidence),
            'severity': 'high' if confidence > 0.6 else 'medium' if confidence > 0.3 else 'low',
            'detected_keywords': detected_keywords
        }


# Initialize the detector
detector = HarassmentDetector()

# Emergency contacts
emergency_contacts = {
    "police": {"number": "100", "name": "Police Emergency"},
    "women_helpline": {"number": "1091", "name": "Women Helpline"},
    "child_helpline": {"number": "1098", "name": "Child Helpline"},
    "cyber_crime": {"number": "155620", "name": "Cyber Crime Helpline"}
}

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name')
        mobile = request.form.get('mobile')
        email = request.form.get('email', '')
        password = request.form.get('password')
        emergency_contact = request.form.get('emergency_contact', '')
        
        if not name or not mobile or not password:
            flash('Name, mobile number, and password are required!')
            return render_template('register.html')
        
        # Hash the password
        password_hash = generate_password_hash(password)
        
        conn = get_db_connection()
        try:
            conn.execute(
                'INSERT INTO users (name, mobile, email, password_hash, emergency_contact) VALUES (?, ?, ?, ?, ?)',
                (name, mobile, email, password_hash, emergency_contact)
            )
            conn.commit()
            flash('Registration successful! Please login.')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Mobile number already exists!')
            return render_template('register.html')
        finally:
            conn.close()
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        mobile = request.form.get('mobile')
        password = request.form.get('password')
        
        if not mobile or not password:
            flash('Mobile number and password are required!')
            return render_template('login.html')
        
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE mobile = ?', (mobile,)).fetchone()
        conn.close()
        
        if user and check_password_hash(user['password_hash'], password):
            session['user_id'] = user['id']
            session['user_name'] = user['name']
            session['user_mobile'] = user['mobile']
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid mobile number or password!')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')

@app.route('/incidents')
@login_required
def incidents():
    return render_template('incidents.html')

@app.route('/report')
@login_required
def report():
    return render_template('report.html')

@app.route('/emergency')
@login_required
def emergency():
    return render_template('emergency.html')

@app.route('/camera')
@login_required
def camera():
    return render_template('camera.html')

@app.route('/api/analyze', methods=['POST'])
@login_required
def analyze():
    data = request.json
    analysis_type = data.get('type')
    content = data.get('content', data.get('data', ''))
    is_form_submission = data.get('is_form_submission', False)
    session_key = data.get('session_key', 'default')
    
    try:
        if analysis_type == 'text':
            result = detector.analyze_text(content)
        elif analysis_type == 'image':
            result = detector.analyze_image(content)
        elif analysis_type == 'video':
            result = detector.analyze_video_frame(content)
        else:
            return jsonify({'error': 'Invalid analysis type'}), 400
        
        # Only create incidents if it's a form submission (not real-time analysis)
        if is_form_submission and result.get('harassment_detected'):
            conn = get_db_connection()
            cursor = conn.cursor()
            
            try:
                cursor.execute('''
                    INSERT INTO incidents (user_id, type, severity, description, location, 
                                         status, confidence, harassment_detected, auto_detected, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ''', (
                    session['user_id'],
                    analysis_type,
                    result.get('severity', 'low'),
                    content[:500] if len(content) > 500 else content,
                    'Unknown',
                    'detected',
                    result.get('confidence', 0.0),
                    True,
                    True
                ))
                
                incident_id = cursor.lastrowid
                
                # Store analysis results
                cursor.execute('''
                    INSERT INTO analysis_results (incident_id, patterns, behaviors, analysis_data, created_at)
                    VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ''', (
                    incident_id,
                    ', '.join(result.get('detected_keywords', [])),
                    analysis_type + ' analysis',
                    json.dumps(result)
                ))
                
                conn.commit()
                result['incident_id'] = incident_id
                
                # Emit real-time notification
                socketio.emit('harassment_detected', {
                    'incident_id': incident_id,
                    'type': analysis_type,
                    'severity': result.get('severity'),
                    'confidence': result.get('confidence'),
                    'timestamp': datetime.now().isoformat()
                })
                
            except Exception as e:
                print(f"Database error: {e}")
            finally:
                conn.close()
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/incidents')
@login_required
def get_incidents():
    conn = get_db_connection()
    
    incidents = conn.execute('''
        SELECT i.*, u.name as user_name 
        FROM incidents i 
        JOIN users u ON i.user_id = u.id 
        ORDER BY i.created_at DESC 
        LIMIT 50
    ''').fetchall()
    
    conn.close()
    
    incidents_list = []
    for incident in incidents:
        incidents_list.append({
            'id': incident['id'],
            'user_id': incident['user_id'],
            'user_name': incident['user_name'],
            'type': incident['type'],
            'severity': incident['severity'],
            'description': incident['description'],
            'location': incident['location'],
            'status': incident['status'],
            'confidence': incident['confidence'],
            'harassment_detected': bool(incident['harassment_detected']),
            'auto_detected': bool(incident['auto_detected']),
            'created_at': incident['created_at']
        })
    
    return jsonify(incidents_list)

@app.route('/api/incidents/<int:incident_id>')
@login_required
def get_incident_by_id(incident_id):
    try:
        conn = get_db_connection()
        
        incident = conn.execute('''
            SELECT i.*, u.name as user_name 
            FROM incidents i 
            JOIN users u ON i.user_id = u.id 
            WHERE i.id = ?
        ''', (incident_id,)).fetchone()
        
        conn.close()
        
        if not incident:
            return jsonify({'error': 'Incident not found'}), 404
        
        incident_data = {
            'id': incident['id'],
            'user_id': incident['user_id'],
            'user_name': incident['user_name'],
            'type': incident['type'],
            'severity': incident['severity'],
            'description': incident['description'],
            'location': incident['location'],
            'status': incident['status'],
            'confidence': incident['confidence'],
            'harassment_detected': bool(incident['harassment_detected']),
            'auto_detected': bool(incident['auto_detected']),
            'created_at': incident['created_at']
        }
        
        return jsonify(incident_data)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/incidents/filter')
@login_required
def get_filtered_incidents():
    try:
        # Get filter parameters
        incident_type = request.args.get('type', '')
        severity = request.args.get('severity', '')
        status = request.args.get('status', '')
        search_query = request.args.get('search', '')
        date_from = request.args.get('date_from', '')
        date_to = request.args.get('date_to', '')
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 20))
        
        conn = get_db_connection()
        
        # Build the query with filters
        query = '''
            SELECT i.*, u.name as user_name 
            FROM incidents i 
            JOIN users u ON i.user_id = u.id 
            WHERE 1=1
        '''
        params = []
        
        if incident_type:
            query += ' AND i.type = ?'
            params.append(incident_type)
            
        if severity:
            query += ' AND i.severity = ?'
            params.append(severity)
            
        if status:
            query += ' AND i.status = ?'
            params.append(status)
            
        if search_query:
            query += ' AND (i.description LIKE ? OR i.location LIKE ? OR u.name LIKE ?)'
            search_param = f'%{search_query}%'
            params.extend([search_param, search_param, search_param])
            
        if date_from:
            query += ' AND DATE(i.created_at) >= ?'
            params.append(date_from)
            
        if date_to:
            query += ' AND DATE(i.created_at) <= ?'
            params.append(date_to)
        
        # Get total count for pagination
        count_query = query.replace('SELECT i.*, u.name as user_name', 'SELECT COUNT(*)')
        total_count = conn.execute(count_query, params).fetchone()[0]
        
        # Add ordering and pagination
        query += ' ORDER BY i.created_at DESC LIMIT ? OFFSET ?'
        params.extend([per_page, (page - 1) * per_page])
        
        incidents = conn.execute(query, params).fetchall()
        conn.close()
        
        incidents_list = []
        for incident in incidents:
            incidents_list.append({
                'id': incident['id'],
                'user_id': incident['user_id'],
                'user_name': incident['user_name'],
                'type': incident['type'],
                'severity': incident['severity'],
                'description': incident['description'],
                'location': incident['location'],
                'status': incident['status'],
                'confidence': incident['confidence'],
                'harassment_detected': bool(incident['harassment_detected']),
                'auto_detected': bool(incident['auto_detected']),
                'created_at': incident['created_at']
            })
        
        return jsonify({
            'incidents': incidents_list,
            'total': total_count,
            'page': page,
            'per_page': per_page,
            'total_pages': (total_count + per_page - 1) // per_page
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/update-incident-status', methods=['POST'])
@login_required
def update_incident_status():
    try:
        data = request.json
        incident_id = data.get('incident_id')
        new_status = data.get('status')
        
        if not incident_id or not new_status:
            return jsonify({'status': 'error', 'message': 'Missing incident_id or status'})
        
        # Validate status
        valid_statuses = ['reported', 'detected', 'active', 'solved']
        if new_status not in valid_statuses:
            return jsonify({'status': 'error', 'message': 'Invalid status'})
        
        conn = get_db_connection()
        
        # Update the incident status
        cursor = conn.execute(
            'UPDATE incidents SET status = ? WHERE id = ?',
            (new_status, incident_id)
        )
        
        if cursor.rowcount == 0:
            conn.close()
            return jsonify({'status': 'error', 'message': 'Incident not found'})
        
        conn.commit()
        conn.close()
        
        return jsonify({
            'status': 'success',
            'message': f'Incident status updated to {new_status}'
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Error updating incident status: {str(e)}'
        })

@app.route('/api/analyze-camera-frame', methods=['POST'])
@login_required
def analyze_camera_frame():
    """Analyze camera frame using Python-based MediaPipe analysis"""
    try:
        data = request.get_json()
        frame_data = data.get('frame_data')
        session_key = data.get('session_key', 'default')
        
        if not frame_data:
            return jsonify({'error': 'No frame data provided'}), 400
        
        # Use Python-based analysis
        analysis_result = detector.analyze_video_frame(frame_data)
        print(f"Analysis result: {analysis_result}")
        
        # Check if harassment was detected
        if analysis_result.get('overall_threat_level') in ['HIGH', 'MEDIUM']:
            # Create incident record
            conn = get_db_connection()
            cursor = conn.cursor()
            
            try:
                cursor.execute('''
                    INSERT INTO incidents (user_id, type, severity, description, location, 
                                         status, confidence, harassment_detected, auto_detected, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ''', (
                    session['user_id'],
                    'camera',
                    analysis_result.get('overall_threat_level', 'medium').lower(),
                    f"Camera detected: {', '.join(analysis_result.get('total_harassment_indicators', []))}",
                    'Camera Detection',
                    'detected',
                    analysis_result.get('overall_confidence', 0.0),
                    True,
                    True
                ))
                
                incident_id = cursor.lastrowid
                
                # Store analysis results
                cursor.execute('''
                    INSERT INTO analysis_results (incident_id, patterns, behaviors, analysis_data, created_at)
                    VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ''', (
                    incident_id,
                    ', '.join(analysis_result.get('total_harassment_indicators', [])),
                    'Camera-based detection',
                    json.dumps(analysis_result)
                ))
                
                conn.commit()
                
                # Emit real-time notification
                socketio.emit('harassment_detected', {
                    'incident_id': incident_id,
                    'threat_level': analysis_result.get('overall_threat_level'),
                    'confidence': analysis_result.get('overall_confidence'),
                    'indicators': analysis_result.get('total_harassment_indicators', []),
                    'timestamp': datetime.now().isoformat()
                })
                
            except Exception as e:
                print(f"Database error: {e}")
            finally:
                conn.close()
        
        return jsonify({
            'success': True,
            'analysis': analysis_result,
            'incident_created': analysis_result.get('overall_threat_level') in ['HIGH', 'MEDIUM']
        })
        
    except Exception as e:
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/api/emergency-contacts')
def get_emergency_contacts():
    return jsonify(emergency_contacts)

@app.route('/api/submit-report', methods=['POST'])
@login_required
def submit_report():
    try:
        # Get form data
        incident_type = request.form.get('type')
        severity = request.form.get('severity')
        description = request.form.get('description')
        location = request.form.get('location')
        
        if not all([incident_type, severity, description, location]):
            return jsonify({'status': 'error', 'message': 'All fields are required'}), 400
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Analyze the description text
        analysis_result = detector.analyze_text(description)
        
        # Insert incident
        cursor.execute('''
            INSERT INTO incidents (user_id, type, severity, description, location, 
                                 status, confidence, harassment_detected, auto_detected, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ''', (
            session['user_id'],
            incident_type,
            severity,
            description,
            location,
            'reported',
            analysis_result.get('confidence', 0.0),
            analysis_result.get('harassment_detected', False),
            False
        ))
        
        incident_id = cursor.lastrowid
        
        # Store analysis results
        cursor.execute('''
            INSERT INTO analysis_results (incident_id, patterns, behaviors, analysis_data, created_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
        ''', (
            incident_id,
            ', '.join(analysis_result.get('detected_keywords', [])),
            'Text analysis from report',
            json.dumps(analysis_result)
        ))
        
        # Handle file uploads
        uploaded_files = []
        if 'attachments' in request.files:
            files = request.files.getlist('attachments')
            for file in files:
                if file and file.filename:
                    # Generate unique filename
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    filename = f"{timestamp}_{file.filename.replace(' ', '_')}"
                    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    
                    # Save file
                    file.save(file_path)
                    
                    # Store file info in database
                    cursor.execute('''
                        INSERT INTO files (incident_id, filename, original_name, file_path, file_size, created_at)
                        VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ''', (
                        incident_id,
                        filename,
                        file.filename,
                        file_path,
                        os.path.getsize(file_path)
                    ))
                    
                    uploaded_files.append(filename)
        
        conn.commit()
        conn.close()
        
        # Emit real-time notification
        socketio.emit('incident_reported', {
            'incident_id': incident_id,
            'type': incident_type,
            'severity': severity,
            'harassment_detected': analysis_result.get('harassment_detected', False),
            'timestamp': datetime.now().isoformat()
        })
        
        return jsonify({
            'status': 'success',
            'message': 'Report submitted successfully!',
            'incident_id': incident_id,
            'uploaded_files': uploaded_files,
            'analysis': analysis_result
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Error submitting report: {str(e)}'
        }), 500

# Socket events
@socketio.on('connect')
def handle_connect():
    if 'user_id' in session:
        print(f"User {session['user_name']} connected")
        emit('status', {'msg': f"Connected as {session['user_name']}"})

@socketio.on('disconnect')
def handle_disconnect():
    if 'user_id' in session:
        print(f"User {session['user_name']} disconnected")

@app.route('/api/send-alert', methods=['POST'])
@login_required
def send_alert():
    """Send emergency alert to contacts and store in database"""
    try:
        data = request.get_json()
        alert_type = data.get('type', 'emergency')
        message = data.get('message', 'Emergency alert')
        location = data.get('location', 'Unknown')
        priority = data.get('priority', 'normal')
        
        # Store alert in database
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO incidents (user_id, type, severity, description, location, 
                                 status, confidence, harassment_detected, auto_detected, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ''', (
            session['user_id'],
            alert_type,
            priority,
            message,
            location,
            'emergency_alert',
            1.0,
            True,
            True
        ))
        
        incident_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        # Emit real-time alert to all connected users
        socketio.emit('emergency_alert', {
            'incident_id': incident_id,
            'type': alert_type,
            'message': message,
            'location': location,
            'priority': priority,
            'user_id': session['user_id'],
            'timestamp': datetime.now().isoformat()
        }, broadcast=True)
        
        return jsonify({
            'success': True,
            'message': 'Emergency alert sent successfully',
            'incident_id': incident_id
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to send alert: {str(e)}'}), 500

if __name__ == '__main__':
    print("Starting Safety Squad - Women Harassment Detection System")
    print("Python-based classification enabled!")
    socketio.run(app, debug=True, host='0.0.0.0', port=4000)
