# modules/video_engine.py
# Fixed:
#   - Removed cv2.imshow() — no more popup window during interview
#   - Runs completely silent in background
#   - Better eye contact and confidence scoring
#   - Handles camera not available gracefully

import cv2
import mediapipe as mp
import numpy as np
import threading
import time

# ── MEDIAPIPE SETUP (0.10.9 old API) ─────────────────
mp_face_mesh = mp.solutions.face_mesh

# Global tracking data
tracking_data = {
    "eye_contact_frames" : 0,
    "total_frames"       : 0,
    "expressions"        : [],
    "head_poses"         : [],
    "is_running"         : False
}


# ── ANALYSIS FUNCTIONS ────────────────────────────────

def get_eye_contact_ratio(landmarks, frame_width, frame_height):
    """Check if candidate is looking at camera (nose centred)."""
    try:
        nose_tip = landmarks[4]
        nose_x   = nose_tip.x * frame_width
        center_x = frame_width / 2
        offset   = abs(nose_x - center_x) / frame_width
        return offset < 0.15  # True = looking at camera
    except Exception:
        return False


def get_head_pose(landmarks):
    """Detect head direction: straight, left, or right."""
    try:
        nose      = landmarks[4]
        left_ear  = landmarks[234]
        right_ear = landmarks[454]

        nose_offset = nose.x - (left_ear.x + right_ear.x) / 2

        if abs(nose_offset) < 0.05:
            return "straight"
        elif nose_offset > 0.05:
            return "right"
        else:
            return "left"
    except Exception:
        return "straight"


def get_expression(landmarks):
    """Detect basic expression: smiling, talking, or neutral."""
    try:
        left_mouth  = landmarks[61]
        right_mouth = landmarks[291]
        top_lip     = landmarks[13]
        bottom_lip  = landmarks[14]

        mouth_width  = abs(right_mouth.x - left_mouth.x)
        mouth_height = abs(bottom_lip.y  - top_lip.y)
        ratio        = mouth_height / mouth_width if mouth_width > 0 else 0

        if ratio > 0.15:
            return "talking"
        elif mouth_width > 0.4:
            return "smiling"
        else:
            return "neutral"
    except Exception:
        return "neutral"


def analyze_frame(frame, face_mesh):
    """Analyse a single frame — update tracking_data."""
    global tracking_data

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results   = face_mesh.process(rgb_frame)

    tracking_data["total_frames"] += 1

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        h, w      = frame.shape[:2]

        # Eye contact
        if get_eye_contact_ratio(landmarks, w, h):
            tracking_data["eye_contact_frames"] += 1

        # Head pose
        pose = get_head_pose(landmarks)
        tracking_data["head_poses"].append(pose)

        # Expression
        expression = get_expression(landmarks)
        tracking_data["expressions"].append(expression)


# ── BACKGROUND VIDEO LOOP ─────────────────────────────

def start_video_analysis():
    """
    Capture and analyse video in background.
    FIXED: No cv2.imshow() — completely silent, no popup window.
    """
    global tracking_data

    # Reset tracking data
    tracking_data = {
        "eye_contact_frames" : 0,
        "total_frames"       : 0,
        "expressions"        : [],
        "head_poses"         : [],
        "is_running"         : True
    }

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Cannot open camera for video analysis")
        tracking_data["is_running"] = False
        return

    # Set resolution for performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("🎥 Video analysis started (silent background)")

    with mp_face_mesh.FaceMesh(
        max_num_faces            = 1,
        refine_landmarks         = True,
        min_detection_confidence = 0.5,
        min_tracking_confidence  = 0.5
    ) as face_mesh:

        frame_count = 0

        while tracking_data["is_running"]:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame_count += 1
            # Process every 3rd frame for better CPU performance
            if frame_count % 3 == 0:
                analyze_frame(frame, face_mesh)

            # NO cv2.imshow() here — runs completely silently!
            time.sleep(0.03)

    cap.release()
    print("🎥 Video analysis stopped")


def stop_video_analysis():
    """Stop video analysis and return calculated scores."""
    global tracking_data
    tracking_data["is_running"] = False
    time.sleep(1)  # Give thread time to finish cleanly
    return get_video_scores()


def get_video_scores():
    """Calculate final scores from all tracked frames."""
    global tracking_data

    total = tracking_data["total_frames"]

    if total == 0:
        print("⚠️ No video frames analysed — using default scores")
        return {
            "eye_contact_score" : 5,
            "confidence_score"  : 5,
            "expression_score"  : 5,
            "head_pose_score"   : 5
        }

    # Eye contact score (0-10)
    eye_ratio  = tracking_data["eye_contact_frames"] / total
    eye_score  = round(min(10, eye_ratio * 10), 1)

    # Head pose score (0-10) — straight = good
    poses          = tracking_data["head_poses"]
    straight_count = poses.count("straight") if poses else 0
    pose_ratio     = straight_count / len(poses) if poses else 0.5
    pose_score     = round(min(10, pose_ratio * 10), 1)

    # Expression score (0-10) — smiling/talking = positive
    expressions    = tracking_data["expressions"]
    if expressions:
        smile_count   = expressions.count("smiling")
        neutral_count = expressions.count("neutral")
        talk_count    = expressions.count("talking")
        positive      = (smile_count + neutral_count + talk_count) / len(expressions)
        expr_score    = round(min(10, positive * 10), 1)
    else:
        expr_score = 5

    # Overall confidence — weighted average
    confidence_score = round(
        (eye_score  * 0.40) +
        (pose_score * 0.35) +
        (expr_score * 0.25), 1
    )

    scores = {
        "eye_contact_score" : eye_score,
        "confidence_score"  : confidence_score,
        "expression_score"  : expr_score,
        "head_pose_score"   : pose_score
    }

    print(f"📊 Video scores: {scores} (frames: {total})")
    return scores


def run_video_in_background():
    """Start video analysis in a background daemon thread."""
    thread = threading.Thread(target=start_video_analysis, daemon=True)
    thread.start()
    return thread