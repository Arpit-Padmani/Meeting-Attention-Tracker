"""
Combined Eye Blink Detector + Gaze Tracker + Head Pose Estimator
("Pupil Patrol" style, now with head pose fusion)

Merges:
  - EAR-based blink counting
  - Iris-angle-based gaze classification + "FOCUS!" alert
  - solvePnP-based head pose (yaw / pitch / roll) estimation

Built on MediaPipe Tasks API (works on Python 3.13 — legacy mp.solutions is broken there).

Setup:
    pip install opencv-contrib-python mediapipe numpy matplotlib

    Download the face landmarker model once:
    curl -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

Run:
    python attention_tracker.py
"""

import cv2
import time
import math
import numpy as np
from collections import deque

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"

# ---------------------------------------------------------------------------
# Landmark indices (MediaPipe FaceMesh topology, same indices in Tasks API
# when the face_landmarker model is used — it always includes iris points)
# ---------------------------------------------------------------------------

# For blink detection (EAR)
LEFT_EYE_EAR = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_EAR = [33, 160, 158, 133, 153, 144]

# For gaze tracking (iris + outline), from the Pupil Patrol article
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

LEFT_EYE_CORNERS = [33, 133]
RIGHT_EYE_CORNERS = [362, 263]

LEFT_EYE_LIDS = [159, 145]
RIGHT_EYE_LIDS = [386, 374]

LEFT_EYE_OUTLINE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_OUTLINE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

# For head pose (solvePnP) — standard 6-point subset used across most
# head-pose tutorials (nose tip, chin, eye outer corners, mouth corners).
HEAD_POSE_LANDMARK_IDS = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye_outer": 33,
    "right_eye_outer": 263,
    "left_mouth": 61,
    "right_mouth": 291,
}

# Generic 3D face model in an arbitrary (mm-ish) coordinate system, with the
# nose tip at the origin. This is the same model most OpenCV head-pose demos
# use — it doesn't need to match the real user's face, it just needs to be
# geometrically plausible for solvePnP to recover a stable rotation.
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),          # nose tip
    (0.0, -330.0, -65.0),     # chin
    (-225.0, 170.0, -135.0),  # left eye outer corner
    (225.0, 170.0, -135.0),   # right eye outer corner
    (-150.0, -150.0, -125.0), # left mouth corner
    (150.0, -150.0, -125.0),  # right mouth corner
], dtype=np.float64)

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

EAR_THRESHOLD = 0.21
BLINK_CONSEC_FRAMES = 2

CENTER_ANGLE = 30
LEFT_ANGLE_MIN, LEFT_ANGLE_MAX = 135, 180
RIGHT_ANGLE_MIN, RIGHT_ANGLE_MAX = -180, -135
UP_ANGLE_MIN, UP_ANGLE_MAX = -135, -45
DOWN_ANGLE_MIN, DOWN_ANGLE_MAX = 45, 135

# Head pose thresholds (degrees) — beyond these, the head counts as "turned away"
HEAD_YAW_THRESHOLD = 20.0    # left/right turn
HEAD_PITCH_THRESHOLD = 18.0  # up/down tilt
HEAD_POSE_SMOOTHING = 5      # rolling window (frames) for EMA-style smoothing

# --- Alert #1: sustained eye closure (drowsiness) ---
# Wall-clock seconds, not frame count, so this doesn't depend on FPS.
EYE_CLOSED_ALERT_SECONDS = 5.0

# --- Alert #2: gaze / head turned away (distraction) ---
# Also wall-clock seconds now, so it behaves the same at any FPS.
GAZE_HEAD_ALERT_SECONDS = 5.0  # tune anywhere in the 4–6s range

# Once an alarm fires, keep it on screen for at least this long even if the
# user corrects (opens eyes / faces forward) right away — otherwise it can
# flash and vanish before it's even noticed.
ALARM_MIN_DISPLAY_SECONDS = 7.0


class AttentionTracker:
    def __init__(self, show_plot=True):
        self.landmarker = self._create_landmarker()

        # Blink state
        self.blink_count = 0
        self.blink_frame_counter = 0
        self.ear_history = deque(maxlen=120)

        # Gaze/head-turn alert state (Alert #2 — distraction)
        self.off_center_start = None
        self.gaze_head_alert = False
        self.gaze_alert_triggered_at = None

        # Eye-closure alert state (Alert #1 — drowsiness)
        self.eye_closed_start = None
        self.eye_closed_alert = False
        self.eye_alert_triggered_at = None

        # Head pose state
        self.yaw_history = deque(maxlen=HEAD_POSE_SMOOTHING)
        self.pitch_history = deque(maxlen=HEAD_POSE_SMOOTHING)
        self.roll_history = deque(maxlen=HEAD_POSE_SMOOTHING)

        self.show_plot = show_plot
        if self.show_plot:
            import matplotlib.pyplot as plt
            self.plt = plt
            self.fig, self.ax = plt.subplots()
            self.line, = self.ax.plot([], [], color="lime")
            self.ax.set_ylim(0, 0.5)
            self.ax.set_xlim(0, 120)
            self.ax.axhline(EAR_THRESHOLD, color="red", linestyle="--", linewidth=1)
            self.ax.set_title("Live EAR")
            self.ax.set_xlabel("Frame")
            self.ax.set_ylabel("EAR")
            self.plt.ion()
            self.plt.show()

    def _create_landmarker(self):
        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=vision.RunningMode.VIDEO,
        )
        return vision.FaceLandmarker.create_from_options(options)

    # ---------------- Blink (EAR) ----------------

    @staticmethod
    def _eye_aspect_ratio(pts):
        p1, p2, p3, p4, p5, p6 = pts
        vertical_1 = np.linalg.norm(p2 - p6)
        vertical_2 = np.linalg.norm(p3 - p5)
        horizontal = np.linalg.norm(p1 - p4)
        return (vertical_1 + vertical_2) / (2.0 * horizontal)

    @staticmethod
    def _get_points(landmarks, indices, w, h):
        return np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in indices])

    def _update_blinks(self, landmarks, w, h, frame):
        left_pts = self._get_points(landmarks, LEFT_EYE_EAR, w, h)
        right_pts = self._get_points(landmarks, RIGHT_EYE_EAR, w, h)

        left_ear = self._eye_aspect_ratio(left_pts)
        right_ear = self._eye_aspect_ratio(right_pts)
        avg_ear = (left_ear + right_ear) / 2.0
        self.ear_history.append(avg_ear)

        eye_color = (0, 0, 255) if avg_ear < EAR_THRESHOLD else (0, 255, 0)
        cv2.polylines(frame, [left_pts.astype(np.int32)], True, eye_color, 1)
        cv2.polylines(frame, [right_pts.astype(np.int32)], True, eye_color, 1)

        if avg_ear < EAR_THRESHOLD:
            self.blink_frame_counter += 1
        else:
            if self.blink_frame_counter >= BLINK_CONSEC_FRAMES:
                self.blink_count += 1
            self.blink_frame_counter = 0

        cv2.putText(frame, f"EAR: {avg_ear:.2f}", (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Blinks: {self.blink_count}", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if self.show_plot:
            ys = list(self.ear_history)
            xs = list(range(len(ys)))
            self.line.set_data(xs, ys)
            self.ax.set_xlim(0, max(120, len(ys)))
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()

        return avg_ear

    def _update_eye_closure_alert(self, avg_ear, current_time):
        """Alert #1: eyes have been continuously closed for
        EYE_CLOSED_ALERT_SECONDS. Uses wall-clock time so it behaves the
        same regardless of camera FPS. Once it fires, it stays on screen
        for at least ALARM_MIN_DISPLAY_SECONDS even if eyes reopen right
        away, so the alert is actually noticeable rather than flashing by."""
        if avg_ear < EAR_THRESHOLD:
            if self.eye_closed_start is None:
                self.eye_closed_start = current_time
            elapsed = current_time - self.eye_closed_start
            if elapsed >= EYE_CLOSED_ALERT_SECONDS and not self.eye_closed_alert:
                self.eye_closed_alert = True
                self.eye_alert_triggered_at = current_time
        else:
            # Eyes are open again — stop the closure timer regardless, but
            # only clear an already-firing alert once it's been shown long
            # enough to actually register with the user.
            self.eye_closed_start = None
            if self.eye_closed_alert:
                shown_for = current_time - self.eye_alert_triggered_at
                if shown_for >= ALARM_MIN_DISPLAY_SECONDS:
                    self.eye_closed_alert = False
                    self.eye_alert_triggered_at = None

        return self.eye_closed_alert

    # ---------------- Gaze (iris angle) ----------------

    def _draw_eye_angular(self, landmarks, w, h, frame,
                           iris_idxs, corner_idxs, lid_idxs, outline_idxs):
        # Outline
        pts = np.array([
            (int(landmarks[i].x * w), int(landmarks[i].y * h))
            for i in outline_idxs
        ])
        cv2.polylines(frame, [pts], True, (0, 255, 255), 1)

        # Corners
        corners = []
        for i in corner_idxs:
            x = int(landmarks[i].x * w)
            y = int(landmarks[i].y * h)
            corners.append((x, y))
            cv2.circle(frame, (x, y), 2, (50, 255, 50), -1)

        # Eyelids
        y_top = landmarks[lid_idxs[0]].y * h
        y_bottom = landmarks[lid_idxs[1]].y * h
        for i in lid_idxs:
            x = int(landmarks[i].x * w)
            y = int(landmarks[i].y * h)
            cv2.circle(frame, (x, y), 2, (0, 165, 255), -1)

        # Iris + center
        iris_pts = []
        for i in iris_idxs:
            x = int(landmarks[i].x * w)
            y = int(landmarks[i].y * h)
            iris_pts.append((x, y))
            cv2.circle(frame, (x, y), 2, (255, 105, 180), -1)
        (cx, cy), _ = cv2.minEnclosingCircle(np.array(iris_pts, dtype=np.int32))
        cx, cy = int(cx), int(cy)
        cv2.circle(frame, (cx, cy), 2, (0, 0, 255), -1)

        # Eye center
        x_center = (corners[0][0] + corners[1][0]) // 2
        y_center = int((y_top + y_bottom) / 2)
        cv2.circle(frame, (x_center, y_center), 2, (0, 0, 255), -1)

        # Angle
        dx = cx - x_center
        dy = cy - y_center
        theta = math.degrees(math.atan2(dy, dx))

        # Classify
        if -CENTER_ANGLE <= theta <= CENTER_ANGLE:
            d = "Center"
        elif LEFT_ANGLE_MIN <= theta <= LEFT_ANGLE_MAX or RIGHT_ANGLE_MIN <= theta <= RIGHT_ANGLE_MAX:
            d = "Left"
        elif UP_ANGLE_MIN <= theta <= UP_ANGLE_MAX:
            d = "Up"
        elif DOWN_ANGLE_MIN <= theta <= DOWN_ANGLE_MAX:
            d = "Down"
        else:
            d = "Right" if CENTER_ANGLE < theta < DOWN_ANGLE_MIN else "Left"

        return d

    def _update_gaze(self, landmarks, w, h, frame):
        directions = [
            self._draw_eye_angular(landmarks, w, h, frame,
                                    LEFT_IRIS, LEFT_EYE_CORNERS, LEFT_EYE_LIDS, LEFT_EYE_OUTLINE),
            self._draw_eye_angular(landmarks, w, h, frame,
                                    RIGHT_IRIS, RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS, RIGHT_EYE_OUTLINE),
        ]

        counts = {d: directions.count(d) for d in set(directions)}
        gaze = max(counts, key=counts.get)

        cv2.putText(frame, f"Gaze: {gaze}", (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        return gaze
    # ---------------- Head pose (solvePnP) ----------------

    @staticmethod
    def _camera_matrix(w, h):
        focal_length = w
        center = (w / 2.0, h / 2.0)
        return np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ], dtype=np.float64)

    @staticmethod
    def _rotation_matrix_to_euler(rmat):
        """Returns pitch, yaw, roll in degrees from a 3x3 rotation matrix."""
        sy = math.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            pitch = math.atan2(rmat[2, 1], rmat[2, 2])
            yaw = math.atan2(-rmat[2, 0], sy)
            roll = math.atan2(rmat[1, 0], rmat[0, 0])
        else:
            pitch = math.atan2(-rmat[1, 2], rmat[1, 1])
            yaw = math.atan2(-rmat[2, 0], sy)
            roll = 0

        return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)

    def _estimate_head_pose(self, landmarks, w, h, frame):
        image_points = np.array([
            (landmarks[HEAD_POSE_LANDMARK_IDS["nose_tip"]].x * w,
             landmarks[HEAD_POSE_LANDMARK_IDS["nose_tip"]].y * h),
            (landmarks[HEAD_POSE_LANDMARK_IDS["chin"]].x * w,
             landmarks[HEAD_POSE_LANDMARK_IDS["chin"]].y * h),
            (landmarks[HEAD_POSE_LANDMARK_IDS["left_eye_outer"]].x * w,
             landmarks[HEAD_POSE_LANDMARK_IDS["left_eye_outer"]].y * h),
            (landmarks[HEAD_POSE_LANDMARK_IDS["right_eye_outer"]].x * w,
             landmarks[HEAD_POSE_LANDMARK_IDS["right_eye_outer"]].y * h),
            (landmarks[HEAD_POSE_LANDMARK_IDS["left_mouth"]].x * w,
             landmarks[HEAD_POSE_LANDMARK_IDS["left_mouth"]].y * h),
            (landmarks[HEAD_POSE_LANDMARK_IDS["right_mouth"]].x * w,
             landmarks[HEAD_POSE_LANDMARK_IDS["right_mouth"]].y * h),
        ], dtype=np.float64)

        camera_matrix = self._camera_matrix(w, h)
        dist_coeffs = np.zeros((4, 1))  # assume no lens distortion

        success, rotation_vec, translation_vec = cv2.solvePnP(
            MODEL_POINTS_3D, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return None

        rmat, _ = cv2.Rodrigues(rotation_vec)
        pitch, yaw, roll = self._rotation_matrix_to_euler(rmat)

        # Normalize pitch so "looking straight at camera" is ~0 rather than ~180
        if pitch > 90:
            pitch -= 180
        elif pitch < -90:
            pitch += 180

        self.pitch_history.append(pitch)
        self.yaw_history.append(yaw)
        self.roll_history.append(roll)

        smooth_pitch = float(np.mean(self.pitch_history))
        smooth_yaw = float(np.mean(self.yaw_history))
        smooth_roll = float(np.mean(self.roll_history))

        # Draw a direction line from the nose tip along the estimated pose,
        # projecting a point 300 units out along the model's Z axis.
        nose_end_3d = np.array([(0.0, 0.0, 300.0)])
        nose_end_2d, _ = cv2.projectPoints(
            nose_end_3d, rotation_vec, translation_vec, camera_matrix, dist_coeffs
        )
        p1 = (int(image_points[0][0]), int(image_points[0][1]))
        p2 = (int(nose_end_2d[0][0][0]), int(nose_end_2d[0][0][1]))
        cv2.line(frame, p1, p2, (255, 0, 255), 2)

        for (x, y) in image_points:
            cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 255), -1)

        turned_away = (
            abs(smooth_yaw) > HEAD_YAW_THRESHOLD
            or abs(smooth_pitch) > HEAD_PITCH_THRESHOLD
        )

        cv2.putText(frame, f"Yaw: {smooth_yaw:+.1f}  Pitch: {smooth_pitch:+.1f}  Roll: {smooth_roll:+.1f}",
                    (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 0, 255), 2)
        cv2.putText(frame, f"Head: {'Turned away' if turned_away else 'Facing forward'}",
                    (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255) if turned_away else (0, 255, 0), 2)

        return {"pitch": smooth_pitch, "yaw": smooth_yaw, "roll": smooth_roll, "turned_away": turned_away}

    # ---------------- Alert #2: head turned away (distraction) ----------------

    def _update_gaze_head_alert(self, head_pose, current_time):
        """Alert #2: head turned away from the screen (using the head-pose
        forward/away status only — it's the reliable signal; per-direction
        eye-gaze classification was noisy and is no longer used to drive
        this alert), sustained for GAZE_HEAD_ALERT_SECONDS wall-clock
        seconds. Once it fires, it stays on screen for at least
        ALARM_MIN_DISPLAY_SECONDS even if the head faces forward again
        right away, so the alert is actually noticeable."""
        head_turned_away = bool(head_pose and head_pose["turned_away"])

        if head_turned_away:
            if self.off_center_start is None:
                self.off_center_start = current_time
            elapsed = current_time - self.off_center_start
            if elapsed >= GAZE_HEAD_ALERT_SECONDS and not self.gaze_head_alert:
                self.gaze_head_alert = True
                self.gaze_alert_triggered_at = current_time
        else:
            # Facing forward again — stop the off-center timer regardless,
            # but only clear an already-firing alert once it's been shown
            # long enough to actually register with the user.
            self.off_center_start = None
            if self.gaze_head_alert:
                shown_for = current_time - self.gaze_alert_triggered_at
                if shown_for >= ALARM_MIN_DISPLAY_SECONDS:
                    self.gaze_head_alert = False
                    self.gaze_alert_triggered_at = None

        return self.gaze_head_alert

    # ---------------- Shared FOCUS! overlay ----------------

    @staticmethod
    def _draw_focus_overlay(frame, w, h, message):
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        cv2.putText(frame, "FOCUS!", (w // 3, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
        cv2.putText(frame, message, (w // 3 - 20, h // 2 + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # ---------------- Main loop ----------------

    def process_video(self, video_source=0):
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            raise RuntimeError("Could not open video source")

        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)

            result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]
                avg_ear = self._update_blinks(landmarks, w, h, frame)
                gaze = self._update_gaze(landmarks, w, h, frame)
                head_pose = self._estimate_head_pose(landmarks, w, h, frame)

                current_time = time.time()
                eyes_closed_alert = self._update_eye_closure_alert(avg_ear, current_time)
                gaze_head_alert = self._update_gaze_head_alert(head_pose, current_time)

                # Priority: eyes-closed (drowsiness) checked first, then
                # head-turn (distraction). Only one overlay drawn at a time.
                if eyes_closed_alert:
                    self._draw_focus_overlay(frame, w, h, "Eyes closed too long")
                elif gaze_head_alert:
                    self._draw_focus_overlay(frame, w, h, "Looking outside / taking away")
            else:
                # No face -> reset both alert streaks rather than let a
                # dropped detection silently trigger/hold a false alert.
                self.off_center_start = None
                self.gaze_head_alert = False
                self.gaze_alert_triggered_at = None
                self.eye_closed_start = None
                self.eye_closed_alert = False
                self.eye_alert_triggered_at = None
                cv2.putText(frame, "No face detected", (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Attention Tracker — Blink + Gaze + Head Pose", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print(f"Total blinks detected: {self.blink_count}")


if __name__ == "__main__":
    tracker = AttentionTracker(show_plot=True)
    tracker.process_video(video_source=0)