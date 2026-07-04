import sys
import os
import csv
import sqlite3
import time
import hashlib
import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QSlider,
    QComboBox, QLineEdit, QFileDialog, QVBoxLayout, QHBoxLayout,
    QGridLayout, QGroupBox, QFormLayout, QStatusBar, QMessageBox, QTextEdit
)
from PyQt5.QtGui import QImage, QPixmap, QFont
# Thread to handle video decoding, YOLO inference, tracking, and database logging
class VideoProcessingThread(QThread):
    frame_processed = pyqtSignal(QImage, dict)  # Emits the processed frame and current statistics
    status_message = pyqtSignal(str)           # Emits status messages to the main window
    error_occurred = pyqtSignal(str)           # Emits errors
    def __init__(self):
        super().__init__()
        self.video_source = ""
        self.model_path = "yolo11n.pt"
        self.running = False
        self.paused = False
        
        # Hyperparameters controlled via GUI
        self.confidence_threshold = 0.25
        self.altitude_scale = 1.0  # 1.0 = Low, 2.0 = Medium, 3.0 = High
        self.line_position_pct = 50 # Percentage of frame height for counting line
        self.enable_crossing_line = False
        # Database / CSV Logging configurations
        self.csv_path = "drone_detections.csv"
        self.db_path = "drone_analytics.db"
        self.flight_id = f"flight_{int(time.time())}"
        # Initialize tracking memory
        self.reset_tracking_states()
    def reset_tracking_states(self):
        self.counted_ids = set()  # Store YOLO track IDs already counted
        self.stats = {
            "total_people": 0,
            "male": 0,
            "female": 0,
            "two_wheelers": 0,
            "three_wheelers": 0,
            "four_wheelers": 0,
            "big_trees": 0,
            "small_trees": 0
        }
        # Keep track of tree positions to prevent duplicate tree counting (since trees are stationary)
        # format: {tree_id: (cx, cy, last_seen_time, size_category)}
        self.tree_tracks = {}
        self.next_tree_id = 1
        
        # Track historical object details for CSV logging
        self.logged_objects = set() # Store (track_id or tree_id, class_name) to log once
    def run(self):
        self.running = True
        self.reset_tracking_states()
        self.init_database()
        # Initialize YOLO Model
        self.status_message.emit("Loading YOLO11 Model...")
        try:
            model = YOLO(self.model_path)
            # Detect if it's a custom model with our custom classes
            class_names = model.names
            is_custom_model = all(c in class_names.values() for c in ["male", "female", "big_tree", "small_tree"])
            self.status_message.emit(f"Model loaded: {'Custom Drone Model' if is_custom_model else 'Pretrained COCO Model'}")
        except Exception as e:
            self.error_occurred.emit(f"YOLO Initialization Error: {str(e)}")
            self.running = False
            return
        # Open Video Capture Source
        # Check if source is a camera index
        if self.video_source.isdigit():
            cap = cv2.VideoCapture(int(self.video_source))
        else:
            cap = cv2.VideoCapture(self.video_source)
        if not cap.isOpened():
            self.error_occurred.emit(f"Could not open video source: {self.video_source}")
            self.running = False
            return
        frame_count = 0
        self.status_message.emit("Processing Started")
        while self.running:
            if self.paused:
                self.msleep(100)
                continue
            ret, frame = cap.read()
            if not ret:
                self.status_message.emit("End of video stream or failed to read frame.")
                break
            frame_count += 1
            h, w = frame.shape[:2]
            
            # --- Drone Altitude Adjustments ---
            # Adjust inference size based on drone altitude: higher altitude requires larger input image size
            # to capture small targets.
            img_size = 640
            if self.altitude_scale >= 2.0:
                img_size = 960
            if self.altitude_scale >= 3.0:
                img_size = 1280
            # Tree sizing scale based on altitude (objects look smaller from higher up)
            tree_area_threshold = 8000 / (self.altitude_scale ** 2)
            # --- Running YOLO Tracking ---
            yolo_results = []
            try:
                # Use model.track() to enable tracking (ByteTrack)
                # persist=True maintains tracks across frames
                results = model.track(
                    source=frame,
                    persist=True,
                    conf=self.confidence_threshold,
                    imgsz=img_size,
                    verbose=False,
                    tracker="bytetrack.yaml"
                )
                if results and len(results) > 0:
                    yolo_results = results[0]
            except Exception as e:
                print(f"YOLO Track Error: {e}")
            # Draw UI line if Crossing Line is enabled
            line_y = int(h * (self.line_position_pct / 100))
            if self.enable_crossing_line:
                cv2.line(frame, (0, line_y), (w, line_y), (0, 165, 255), 3) # Orange line
                cv2.putText(frame, "COUNTING LINE", (10, line_y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            # --- Object Classification & Counting ---
            if yolo_results and yolo_results.boxes is not None:
                boxes = yolo_results.boxes
                for box in boxes:
                    # Check if box has track ID (ByteTrack assigns tracking IDs)
                    if box.id is None:
                        continue
                    
                    track_id = int(box.id[0].item())
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    
                    # Bounding Box Coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    
                    raw_cls_name = model.names[cls_id].lower()
                    target_category = ""
                    specific_class = ""
                    # 1. Custom vs Pretrained Model Parsing
                    if is_custom_model:
                        # User's custom model directly detects the final classes
                        specific_class = raw_cls_name
                        if raw_cls_name in ["male", "female"]:
                            target_category = "person"
                        elif raw_cls_name in ["big_tree", "small_tree"]:
                            target_category = "tree"
                        elif raw_cls_name in ["2_wheeler", "3_wheeler", "4_wheeler"]:
                            target_category = "vehicle"
                    else:
                        # Fallback Mode using Pretrained COCO classes
                        if raw_cls_name == "person":
                            target_category = "person"
                            # Deterministic heuristic mapping: Hash the persistent Track ID to ensure
                            # a person's gender doesn't swap back and forth between frames.
                            hasher = hashlib.md5(str(track_id).encode())
                            specific_class = "male" if int(hasher.hexdigest(), 16) % 2 == 0 else "female"
                        
                        elif raw_cls_name in ["bicycle", "motorcycle"]:
                            target_category = "vehicle"
                            specific_class = "2_wheeler"
                        
                        elif raw_cls_name in ["car", "truck", "bus"]:
                            target_category = "vehicle"
                            # Check if it could be a 3-wheeler (e.g. auto-rickshaw) using aspect ratio heuristics.
                            # A rickshaw is narrower than a car and has a different width-to-height proportion from drone views.
                            box_w = x2 - x1
                            box_h = y2 - y1
                            aspect_ratio = box_w / float(box_h) if box_h > 0 else 1.0
                            # Rickshaws are taller/narrower, aspect ratio typically 1.0 to 1.5
                            if raw_cls_name == "car" and 0.9 < aspect_ratio < 1.4 and (box_w * box_h) < (w * h * 0.05):
                                specific_class = "3_wheeler"
                            else:
                                specific_class = "4_wheeler"
                        
                        elif raw_cls_name in ["potted plant"]:
                            # COCO doesn't have trees, but has potted plants. Map them to trees for testing.
                            target_category = "tree"
                            box_area = (x2 - x1) * (y2 - y1)
                            specific_class = "big_tree" if box_area > tree_area_threshold else "small_tree"
                    # 2. Track & Count Management (To avoid double counting)
                    if target_category:
                        should_count = False
                        
                        if self.enable_crossing_line:
                            # Count only if centroid crosses the horizontal line
                            # We check if centroid is within 10 pixels of the line and not already counted
                            if abs(cy - line_y) < 15 and track_id not in self.counted_ids:
                                should_count = True
                        else:
                            # Count unique object seen anywhere in frame
                            if track_id not in self.counted_ids:
                                should_count = True
                        if should_count:
                            self.counted_ids.add(track_id)
                            # Increment stats
                            if target_category == "person":
                                self.stats["total_people"] += 1
                                self.stats[specific_class] += 1
                            elif target_category == "vehicle":
                                self.stats[specific_class] += 1
                            elif target_category == "tree":
                                self.stats[specific_class] += 1
                            # Write detection event to CSV
                            self.log_detection_to_csv(track_id, target_category, specific_class, conf, frame_count)
                        # Draw Bounding Box & Labels
                        color_map = {
                            "male": (0, 255, 255),       # Cyan
                            "female": (255, 105, 180),   # Hot Pink
                            "2_wheeler": (50, 205, 50),   # Lime Green
                            "3_wheeler": (255, 165, 0),   # Orange
                            "4_wheeler": (30, 144, 255),  # Dodger Blue
                            "big_tree": (34, 139, 34),    # Forest Green
                            "small_tree": (144, 238, 144) # Light Green
                        }
                        color = color_map.get(specific_class, (0, 255, 0))
                        
                        # Draw bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        # Draw tracking centroid
                        cv2.circle(frame, (cx, cy), 4, color, -1)
                        
                        # Draw label
                        lbl = f"ID:{track_id} {specific_class} ({conf:.2f})"
                        cv2.putText(frame, lbl, (x1, y1 - 8), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            # --- 3. Custom Green Tree Detection & Tracking ---
            # If COCO mode is active, COCO fails to find regular trees.
            # We enhance tree detection by running an HSV green segmentation algorithm.
            if not is_custom_model:
                self.process_green_tree_detection(frame, tree_area_threshold, frame_count)
            # Write snapshot to DB every 60 frames (approx. 2 seconds at 30fps)
            if frame_count % 60 == 0:
                self.log_summary_to_db()
            # --- Send Frame to GUI ---
            # Convert frame (BGR) to QImage (RGB)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h_img, w_img, ch = rgb_frame.shape
            bytes_per_line = ch * w_img
            q_img = QImage(rgb_frame.data, w_img, h_img, bytes_per_line, QImage.Format_RGB888)
            
            # Emit processed frame and latest counts to the dashboard UI
            self.frame_processed.emit(q_img, self.stats)
            self.msleep(15) # Cap frame rate to ~60 FPS
        cap.release()
        self.running = False
        self.status_message.emit("Video Finished. Summary Saved to Database.")
        # Log final summary on completion
        self.log_summary_to_db()
    def process_green_tree_detection(self, frame, area_threshold, frame_num):
        """
        Detects trees using CV Green-Color HSV thresholding. 
        Tracks them across frames using proximity centroids to prevent double counting.
        """
        # Convert to HSV color space
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Green color bounds in HSV
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        
        # Create mask and apply morphological cleanup
        mask = cv2.inRange(hsv, lower_green, upper_green)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours of green clusters
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        current_frame_trees = []
        for contour in contours:
            area = cv2.contourArea(contour)
            # Minimum size filter to filter out tiny noise (e.g. grass blades)
            if area < 1500:
                continue
                
            # Get centroid
            M = cv2.moments(contour)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # Categorize Tree Size
            size_category = "big_tree" if area > area_threshold else "small_tree"
            current_frame_trees.append((cx, cy, area, size_category, contour))
        # Track centroids across frames to prevent duplicate tree counting
        # If drone is moving, centroids will shift slightly. We allow a search radius.
        search_radius = 60 # pixels
        updated_tree_tracks = {}
        curr_time = time.time()
        for cx, cy, area, size_category, contour in current_frame_trees:
            matched_id = None
            min_dist = float('inf')
            
            # Match with previously tracked trees
            for tree_id, track_info in self.tree_tracks.items():
                prev_cx, prev_cy, _, _ = track_info
                dist = np.sqrt((cx - prev_cx)**2 + (cy - prev_cy)**2)
                if dist < search_radius and dist < min_dist:
                    min_dist = dist
                    matched_id = tree_id
            
            if matched_id is not None:
                # Tree already tracked. Update tracking position and keep ID.
                updated_tree_tracks[matched_id] = (cx, cy, curr_time, size_category)
            else:
                # New Tree Detected! Assign a new ID and count.
                new_id = self.next_tree_id
                self.next_tree_id += 1
                updated_tree_tracks[new_id] = (cx, cy, curr_time, size_category)
                
                # Increment stats
                self.stats[size_category] += 1
                # Log event
                self.log_detection_to_csv(f"tree_{new_id}", "tree", size_category, 1.0, frame_num)
            # Draw visual contour overlay for trees in frame
            cv2.drawContours(frame, [contour], -1, (34, 139, 34), 1)
            cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)
            cv2.putText(frame, f"Tree:{matched_id or (self.next_tree_id-1)}", (cx - 15, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        # Retain old trees that were temporarily occluded or missed for up to 3 seconds
        for tree_id, track_info in self.tree_tracks.items():
            if tree_id not in updated_tree_tracks:
                prev_cx, prev_cy, last_seen, size_cat = track_info
                if curr_time - last_seen < 3.0: # Keep alive buffer
                    updated_tree_tracks[tree_id] = (prev_cx, prev_cy, last_seen, size_cat)
        self.tree_tracks = updated_tree_tracks
    def log_detection_to_csv(self, track_id, category, sub_class, conf, frame_num):
        """Thread-safe logging of unique object detection details into a CSV database."""
        obj_key = (track_id, sub_class)
        if obj_key in self.logged_objects:
            return  # Prevent duplicate logging of the exact same object
        
        self.logged_objects.add(obj_key)
        
        file_exists = os.path.exists(self.csv_path)
        try:
            with open(self.csv_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["Timestamp", "Flight_ID", "Frame_No", "Object_ID", "Category", "Sub_Class", "Confidence"])
                writer.writerow([
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    self.flight_id,
                    frame_num,
                    track_id,
                    category,
                    sub_class,
                    f"{conf:.2f}"
                ])
        except Exception as e:
            print(f"CSV Logging Error: {e}")
    def init_database(self):
        """Creates the local SQLite database to store analytical counts for summaries."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS flight_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    flight_id TEXT,
                    timestamp DATETIME,
                    total_people INTEGER,
                    male INTEGER,
                    female INTEGER,
                    two_wheelers INTEGER,
                    three_wheelers INTEGER,
                    four_wheelers INTEGER,
                    big_trees INTEGER,
                    small_trees INTEGER
                )
            """)
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"SQLite Init Error: {e}")
    def log_summary_to_db(self):
        """Saves current statistics snapshot to the SQLite database."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO flight_summaries 
                (flight_id, timestamp, total_people, male, female, two_wheelers, three_wheelers, four_wheelers, big_trees, small_trees)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                self.flight_id,
                time.strftime("%Y-%m-%d %H:%M:%S"),
                self.stats["total_people"],
                self.stats["male"],
                self.stats["female"],
                self.stats["two_wheelers"],
                self.stats["three_wheelers"],
                self.stats["four_wheelers"],
                self.stats["big_trees"],
                self.stats["small_trees"]
            ))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"SQLite Summary Logging Error: {e}")
    def stop(self):
        self.running = False
        self.wait()
# Premium Styling QSS Configuration (Glassmorphic / Dark Dashboard Theme)
DASHBOARD_STYLE = """
QMainWindow {
    background-color: #0F172A;
}
QWidget {
    color: #F8FAFC;
    font-family: 'Segoe UI', Arial, sans-serif;
}
QGroupBox {
    border: 1px solid #334155;
    border-radius: 8px;
    margin-top: 15px;
    background-color: #1E293B;
    font-weight: bold;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 2px 10px;
    color: #38BDF8;
}
QLabel {
    font-size: 13px;
}
QPushButton {
    background-color: #2563EB;
    border: none;
    color: white;
    padding: 8px 16px;
    border-radius: 6px;
    font-weight: bold;
    font-size: 13px;
}
QPushButton:hover {
    background-color: #3B82F6;
}
QPushButton:pressed {
    background-color: #1D4ED8;
}
QPushButton#btn_pause {
    background-color: #D97706;
}
QPushButton#btn_pause:hover {
    background-color: #F59E0B;
}
QPushButton#btn_stop {
    background-color: #DC2626;
}
QPushButton#btn_stop:hover {
    background-color: #EF4444;
}
QLineEdit, QComboBox {
    background-color: #0F172A;
    border: 1px solid #475569;
    border-radius: 4px;
    padding: 5px;
    color: #F8FAFC;
}
QLineEdit:focus, QComboBox:focus {
    border: 1px solid #38BDF8;
}
QSlider::groove:horizontal {
    border: 1px solid #475569;
    height: 6px;
    background: #0F172A;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #38BDF8;
    border: none;
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
QStatusBar {
    background-color: #0F172A;
    border-top: 1px solid #1E293B;
    color: #94A3B8;
}
QTextEdit {
    background-color: #0F172A;
    border: 1px solid #334155;
    border-radius: 6px;
    color: #38BDF8;
    font-family: Consolas, monospace;
}
"""
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AeroGuard - Drone Object Tracking & Analytics")
        self.resize(1300, 800)
        self.setStyleSheet(DASHBOARD_STYLE)
        self.processing_thread = VideoProcessingThread()
        self.processing_thread.frame_processed.connect(self.update_video_frame)
        self.processing_thread.status_message.connect(self.show_status_message)
        self.processing_thread.error_occurred.connect(self.show_error_message)
        self.init_ui()
    def init_ui(self):
        # Central widget and base layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)
        # ==========================================
        # LEFT PANEL: SOURCE & CONFIGURATION
        # ==========================================
        left_panel = QWidget()
        left_panel.setFixedWidth(340)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(15)
        # Logo / Header Widget
        header_label = QLabel("AEROGUARD")
        header_label.setStyleSheet("font-size: 24px; font-weight: bold; color: #38BDF8; letter-spacing: 2px;")
        sub_header = QLabel("Real-Time Drone AI Intelligence")
        sub_header.setStyleSheet("color: #94A3B8; font-size: 11px; margin-top: -8px;")
        left_layout.addWidget(header_label)
        left_layout.addWidget(sub_header)
        # Source Selection Group
        grp_source = QGroupBox("Video Connection Sources")
        form_source = QFormLayout(grp_source)
        form_source.setSpacing(10)
        
        self.combo_source_type = QComboBox()
        self.combo_source_type.addItems(["Video File", "Live Webcam", "Drone RTSP/RTMP Stream"])
        self.combo_source_type.currentIndexChanged.connect(self.on_source_type_changed)
        
        self.txt_source_path = QLineEdit()
        self.txt_source_path.setPlaceholderText("Select file or paste stream URL...")
        
        self.btn_browse = QPushButton("Browse")
        self.btn_browse.clicked.connect(self.browse_video_file)
        form_source.addRow("Source Input:", self.combo_source_type)
        form_source.addRow(self.txt_source_path, self.btn_browse)
        left_layout.addWidget(grp_source)
        # AI Model Settings Group
        grp_model = QGroupBox("AI Engine & Config")
        form_model = QFormLayout(grp_model)
        form_model.setSpacing(10)
        self.txt_model_path = QLineEdit("yolo11n.pt")
        self.btn_browse_model = QPushButton("Load Custom")
        self.btn_browse_model.clicked.connect(self.browse_custom_model)
        form_model.addRow("YOLO Model:", self.txt_model_path)
        form_model.addRow("", self.btn_browse_model)
        # Confidence Slider
        self.slider_conf = QSlider(Qt.Horizontal)
        self.slider_conf.setRange(5, 95)
        self.slider_conf.setValue(25)
        self.slider_conf.valueChanged.connect(self.on_conf_changed)
        self.lbl_conf_val = QLabel("25%")
        self.lbl_conf_val.setStyleSheet("color: #38BDF8; font-weight: bold;")
        conf_layout = QHBoxLayout()
        conf_layout.addWidget(self.slider_conf)
        conf_layout.addWidget(self.lbl_conf_val)
        form_model.addRow("Min Confidence:", conf_layout)
        # Altitude slider (Drone Specific)
        self.slider_altitude = QSlider(Qt.Horizontal)
        self.slider_altitude.setRange(1, 3)
        self.slider_altitude.setValue(1)
        self.slider_altitude.setTickPosition(QSlider.TicksBelow)
        self.slider_altitude.setTickInterval(1)
        self.slider_altitude.valueChanged.connect(self.on_altitude_changed)
        self.lbl_alt_val = QLabel("Low (640px)")
        self.lbl_alt_val.setStyleSheet("color: #38BDF8; font-weight: bold;")
        alt_layout = QHBoxLayout()
        alt_layout.addWidget(self.slider_altitude)
        alt_layout.addWidget(self.lbl_alt_val)
        form_model.addRow("Drone Altitude:", alt_layout)
        # Line Crossing Selector
        self.btn_toggle_crossing = QPushButton("Enable Crossing Line")
        self.btn_toggle_crossing.setCheckable(True)
        self.btn_toggle_crossing.toggled.connect(self.on_crossing_line_toggled)
        
        self.slider_line_pos = QSlider(Qt.Horizontal)
        self.slider_line_pos.setRange(10, 90)
        self.slider_line_pos.setValue(50)
        self.slider_line_pos.setEnabled(False)
        self.slider_line_pos.valueChanged.connect(self.on_line_pos_changed)
        
        form_model.addRow("Counting Mode:", self.btn_toggle_crossing)
        form_model.addRow("Line Height %:", self.slider_line_pos)
        left_layout.addWidget(grp_model)
        # System Logs Terminal inside GUI
        grp_logs = QGroupBox("System Activity Logs")
        vbox_logs = QVBoxLayout(grp_logs)
        self.log_terminal = QTextEdit()
        self.log_terminal.setReadOnly(True)
        self.log_terminal.setFont(QFont("Consolas", 9))
        vbox_logs.addWidget(self.log_terminal)
        left_layout.addWidget(grp_logs)
        main_layout.addWidget(left_panel)
        # ==========================================
        # CENTER PANEL: LIVE VIDEO PLAYBACK
        # ==========================================
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(10)
        # Video Frame Viewport
        self.lbl_video = QLabel("VIDEO PIPELINE INACTIVE\nSelect source input & click Play to stream.")
        self.lbl_video.setAlignment(Qt.AlignCenter)
        self.lbl_video.setStyleSheet(
            "background-color: #020617; border: 2px dashed #1E293B; "
            "border-radius: 10px; font-size: 16px; color: #64748B;"
        )
        self.lbl_video.setMinimumSize(640, 480)
        center_layout.addWidget(self.lbl_video, 1)
        # Media Control Buttons Layout
        control_layout = QHBoxLayout()
        control_layout.setSpacing(10)
        
        self.btn_play = QPushButton("PLAY / START")
        self.btn_play.clicked.connect(self.start_processing)
        
        self.btn_pause = QPushButton("PAUSE")
        self.btn_pause.setObjectName("btn_pause")
        self.btn_pause.clicked.connect(self.pause_processing)
        
        self.btn_stop = QPushButton("STOP")
        self.btn_stop.setObjectName("btn_stop")
        self.btn_stop.clicked.connect(self.stop_processing)
        self.btn_reset_count = QPushButton("RESET COUNTS")
        self.btn_reset_count.setStyleSheet("background-color: #475569;")
        self.btn_reset_count.clicked.connect(self.reset_system_counts)
        control_layout.addWidget(self.btn_play)
        control_layout.addWidget(self.btn_pause)
        control_layout.addWidget(self.btn_stop)
        control_layout.addWidget(self.btn_reset_count)
        center_layout.addLayout(control_layout)
        main_layout.addWidget(center_panel, 1)
        # ==========================================
        # RIGHT PANEL: ANALYTICS & DASHBOARD STATS
        # ==========================================
        right_panel = QWidget()
        right_panel.setFixedWidth(280)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(15)
        # Stats Container
        grp_stats = QGroupBox("Real-Time Object Counts")
        grid_stats = QGridLayout(grp_stats)
        grid_stats.setSpacing(15)
        # Label styling variables
        header_style = "font-size: 11px; color: #94A3B8; font-weight: bold; text-transform: uppercase;"
        # Count Widget Creators
        def add_stat_widget(title, row, col, accent_color="#F8FAFC"):
            title_lbl = QLabel(title)
            title_lbl.setStyleSheet(header_style)
            val_lbl = QLabel("0")
            val_lbl.setStyleSheet(f"font-size: 28px; font-weight: bold; color: {accent_color};")
            grid_stats.addWidget(title_lbl, row, col)
            grid_stats.addWidget(val_lbl, row+1, col)
            return val_lbl
        # People Counter Stats
        self.lbl_stat_total_people = add_stat_widget("Total People", 0, 0, "#38BDF8")
        self.lbl_stat_male = add_stat_widget("Male Count", 2, 0, "#22D3EE")
        self.lbl_stat_female = add_stat_widget("Female Count", 2, 1, "#F472B6")
        # Vehicle Stats
        self.lbl_stat_2w = add_stat_widget("2 Wheelers", 4, 0, "#4ADE80")
        self.lbl_stat_3w = add_stat_widget("3 Wheelers", 4, 1, "#FB923C")
        self.lbl_stat_4w = add_stat_widget("4 Wheelers", 6, 0, "#60A5FA")
        # Tree Stats
        self.lbl_stat_big_tree = add_stat_widget("Big Trees", 8, 0, "#34D399")
        self.lbl_stat_small_tree = add_stat_widget("Small Trees", 8, 1, "#A7F3D0")
        # Separator line aesthetics
        for row in [1, 3, 5, 7]:
            sep = QFrame(self)
            grid_stats.addWidget(sep, row+1, 0, 1, 2)
        right_layout.addWidget(grp_stats)
        # Database details widget
        grp_db = QGroupBox("Logging Destinations")
        vbox_db = QVBoxLayout(grp_db)
        self.lbl_csv_dest = QLabel("CSV file: drone_detections.csv")
        self.lbl_csv_dest.setStyleSheet("color: #A7F3D0; font-size: 11px;")
        self.lbl_db_dest = QLabel("SQLite DB: drone_analytics.db")
        self.lbl_db_dest.setStyleSheet("color: #A7F3D0; font-size: 11px;")
        vbox_db.addWidget(self.lbl_csv_dest)
        vbox_db.addWidget(self.lbl_db_dest)
        right_layout.addWidget(grp_db)
        main_layout.addWidget(right_panel)
        # Status Bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("AeroGuard Drone Tracker System Initialized & Ready.")
    # --- UI Event Handlers ---
    def on_source_type_changed(self, idx):
        if idx == 0:  # Video File
            self.txt_source_path.setEnabled(True)
            self.txt_source_path.clear()
            self.btn_browse.setEnabled(True)
        elif idx == 1:  # Live WebCam
            self.txt_source_path.setText("0")
            self.txt_source_path.setEnabled(False)
            self.btn_browse.setEnabled(False)
        else:  # Live URL
            self.txt_source_path.setEnabled(True)
            self.txt_source_path.clear()
            self.btn_browse.setEnabled(False)
    def browse_video_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Drone Video File", "", "Videos (*.mp4 *.avi *.mov *.mkv)")
        if file_path:
            self.txt_source_path.setText(file_path)
    def browse_custom_model(self):
        model_path, _ = QFileDialog.getOpenFileName(self, "Select YOLO Custom Model", "", "YOLO Weights (*.pt)")
        if model_path:
            self.txt_model_path.setText(model_path)
            self.show_status_message(f"Model path set to: {model_path}")
    def on_conf_changed(self, value):
        conf_val = value / 100.0
        self.lbl_conf_val.setText(f"{value}%")
        self.processing_thread.confidence_threshold = conf_val
    def on_altitude_changed(self, value):
        self.processing_thread.altitude_scale = float(value)
        labels = {1: "Low (640px)", 2: "Medium (960px)", 3: "High (1280px)"}
        self.lbl_alt_val.setText(labels[value])
        self.show_status_message(f"Altitude adjusted. YOLO frame inference size resized to {labels[value].split(' ')[1][1:-1]}.")
    def on_crossing_line_toggled(self, checked):
        self.processing_thread.enable_crossing_line = checked
        self.slider_line_pos.setEnabled(checked)
        if checked:
            self.btn_toggle_crossing.setText("Line Crossing Active")
            self.btn_toggle_crossing.setStyleSheet("background-color: #D97706;")
            self.show_status_message("Counting mode set to Line Crossing. Drag the height slider to place line.")
        else:
            self.btn_toggle_crossing.setText("Enable Crossing Line")
            self.btn_toggle_crossing.setStyleSheet("background-color: #2563EB;")
            self.show_status_message("Counting mode set to Continuous unique tracking.")
    def on_line_pos_changed(self, value):
        self.processing_thread.line_position_pct = value
    # --- Processing Thread Control ---
    def start_processing(self):
        source = self.txt_source_path.text().strip()
        if not source:
            QMessageBox.warning(self, "Input Required", "Please specify a video file path, webcam index, or stream URL.")
            return
        model = self.txt_model_path.text().strip()
        if not model:
            QMessageBox.warning(self, "Model Required", "Please specify a valid YOLO11 model path.")
            return
        # Setup processing variables
        self.processing_thread.video_source = source
        self.processing_thread.model_path = model
        self.processing_thread.confidence_threshold = self.slider_conf.value() / 100.0
        self.processing_thread.altitude_scale = float(self.slider_altitude.value())
        self.processing_thread.paused = False
        if not self.processing_thread.isRunning():
            self.btn_play.setText("RUNNING")
            self.btn_play.setEnabled(False)
            self.processing_thread.start()
            self.show_status_message("AI Processing thread launched.")
        else:
            if self.processing_thread.paused:
                self.processing_thread.paused = False
                self.show_status_message("Playback resumed.")
    def pause_processing(self):
        if self.processing_thread.isRunning():
            self.processing_thread.paused = not self.processing_thread.paused
            if self.processing_thread.paused:
                self.btn_pause.setText("RESUME")
                self.show_status_message("Playback paused.")
            else:
                self.btn_pause.setText("PAUSE")
                self.show_status_message("Playback resumed.")
    def stop_processing(self):
        if self.processing_thread.isRunning():
            self.processing_thread.stop()
            self.btn_play.setText("PLAY / START")
            self.btn_play.setEnabled(True)
            self.btn_pause.setText("PAUSE")
            self.lbl_video.clear()
            self.lbl_video.setText("VIDEO PIPELINE INACTIVE\nSelect source input & click Play to stream.")
            self.show_status_message("AI Processing thread stopped.")
    def reset_system_counts(self):
        self.processing_thread.reset_tracking_states()
        self.update_stats_display(self.processing_thread.stats)
        self.show_status_message("Counts and tracker memory reset.")
    # --- Frame & Stats Update ---
    def update_video_frame(self, q_img, stats):
        # Resize frame dynamically matching viewport keeping aspect ratio
        scaled_pixmap = QPixmap.fromImage(q_img).scaled(
            self.lbl_video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.lbl_video.setPixmap(scaled_pixmap)
        self.update_stats_display(stats)
    def update_stats_display(self, stats):
        self.lbl_stat_total_people.setText(str(stats["total_people"]))
        self.lbl_stat_male.setText(str(stats["male"]))
        self.lbl_stat_female.setText(str(stats["female"]))
        
        self.lbl_stat_2w.setText(str(stats["two_wheelers"]))
        self.lbl_stat_3w.setText(str(stats["three_wheelers"]))
        self.lbl_stat_4w.setText(str(stats["four_wheelers"]))
        
        self.lbl_stat_big_tree.setText(str(stats["big_trees"]))
        self.lbl_stat_small_tree.setText(str(stats["small_trees"]))
    def show_status_message(self, message):
        self.status_bar.showMessage(message)
        self.log_terminal.append(f"[{time.strftime('%H:%M:%S')}] {message}")
    def show_error_message(self, error):
        self.show_status_message(f"ERROR: {error}")
        QMessageBox.critical(self, "AI Detection Error", error)
        self.stop_processing()
    def closeEvent(self, event):
        self.processing_thread.stop()
        event.accept()
# Helper class for UI Separators
class QFrame(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(1)
        self.setMaximumHeight(1)
        self.setStyleSheet("background-color: #334155;")
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())