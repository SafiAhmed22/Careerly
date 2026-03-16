import json
import time
import threading
import wave
import tempfile
import os
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import mediapipe as mp
import numpy as np
import pyaudio
import whisper
from fer import FER
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ==========================
# CONFIG
# ==========================

API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

AUDIO_RATE     = 16000
AUDIO_CHANNELS = 1
AUDIO_CHUNK    = 1024
AUDIO_FORMAT   = pyaudio.paInt16

# Run FER every N frames (FER is slow — every 10th frame is accurate enough)
EMOTION_EVERY_N_FRAMES = 10

# Camera warm-up frames (DirectShow needs ~20 before exposure stabilises)
CAMERA_WARMUP_FRAMES = 20


# ==========================
# WEBCAM ANALYZER
# ==========================

class WebcamAnalyzer:
    """
    Architecture (solves the Windows cv2.imshow-in-thread crash):
        main thread  ->  _wait_for_enter() calls pump_display()
                         which calls cap.read() + cv2.imshow()
        worker thread -> reads self._frame, runs MediaPipe + FER, updates metrics

    Eye contact uses MediaPipe iris landmarks (468 / 473) for high accuracy.
    FER runs every EMOTION_EVERY_N_FRAMES to keep the loop fast.
    Posture uses averaged left+right shoulder and hip landmarks.
    """

    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.mp_drawing  = mp.solutions.drawing_utils
        self.holistic    = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.emotion_detector = FER(mtcnn=False)   # mtcnn too slow for network streams

        self.cap          = None
        self.running      = False
        self._worker      = None
        self._cam_source  = 0       # stored for reconnection

        # Shared between main thread (writer) and analysis worker (reader)
        self._frame      = None
        self._frame_lock = threading.Lock()

        # Shared between worker (writer) and main thread (reader for overlay)
        self._overlay      = {}
        self._overlay_lock = threading.Lock()

        # Per-answer metrics
        self.total_frames       = 0
        self.eye_contact_frames = 0
        self.hand_motion_score  = 0.0
        self.emotion_counts     = {}
        self.posture_readings   = []
        self.prev_left_hand     = None
        self.prev_right_hand    = None

    # ------------------------------------------------------------------ #
    # Camera lifecycle
    # ------------------------------------------------------------------ #

    def open_camera(self, source=0):
        """
        source = 0           → built-in / USB webcam (tries DSHOW → MSMF → default)
        source = "http://…"  → phone camera stream URL (e.g. IP Webcam app)
        """
        if isinstance(source, str):
            # ---- Phone / IP camera via URL ----
            print(f"  📱  Connecting to phone camera: {source}")
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                raise RuntimeError(
                    f"Could not connect to phone camera at:\n  {source}\n"
                    "Check the URL, ensure the phone and PC are on the same Wi-Fi,\n"
                    "and that the IP Webcam app is running."
                )
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            # Tell FFMPEG to time out reads after 5 s instead of the default 30 s.
            # This means a dropped stream fails fast and triggers _reconnect(),
            # rather than hanging the main thread for 30 seconds.
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,  5000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC,  5000)
            # Warm-up: discard first frames (network stream needs a moment)
            for _ in range(CAMERA_WARMUP_FRAMES):
                cap.read()
            self.cap         = cap
            self._cam_source = source
            print("  ✅  Phone camera connected.")
            return

        # ---- Local webcam (index 0) ----
        backends = [
            (cv2.CAP_DSHOW, "DirectShow"),
            (cv2.CAP_MSMF,  "MSMF"),
            (cv2.CAP_ANY,   "Default"),
        ]
        for backend, name in backends:
            cap = cv2.VideoCapture(0, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                for _ in range(CAMERA_WARMUP_FRAMES):
                    cap.read()
                self.cap         = cap
                self._cam_source = 0
                print(f"  ✅  Camera opened via {name} backend.")
                return
            cap.release()
        raise RuntimeError(
            "Could not open webcam.\n"
            "Ensure the camera is connected and not used by another app."
        )

    def close_camera(self):
        self.running = False
        time.sleep(0.15)
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()

    def _reconnect(self):
        """Silently reconnect the camera stream (handles phone stream timeouts)."""
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass
        time.sleep(0.5)
        try:
            if isinstance(self._cam_source, str):
                cap = cv2.VideoCapture(self._cam_source)
                if cap.isOpened():
                    self.cap = cap
                    return True
            else:
                for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
                    cap = cv2.VideoCapture(0, backend)
                    if cap.isOpened():
                        self.cap = cap
                        return True
        except Exception:
            pass
        return False

    # ------------------------------------------------------------------ #
    # Per-question recording control
    # ------------------------------------------------------------------ #

    def reset_metrics(self):
        self.total_frames       = 0
        self.eye_contact_frames = 0
        self.hand_motion_score  = 0.0
        self.emotion_counts     = {}
        self.posture_readings   = []
        self.prev_left_hand     = None
        self.prev_right_hand    = None

    def start_recording(self):
        self.reset_metrics()
        self.running = True
        self._worker = threading.Thread(target=self._analysis_worker, daemon=True)
        self._worker.start()

    def stop_recording(self):
        self.running = False
        if self._worker:
            self._worker.join(timeout=3)
        return self.get_metrics()

    # ------------------------------------------------------------------ #
    # Main-thread display pump — MUST be called from the main thread
    # ------------------------------------------------------------------ #

    def pump_display(self):
        if not self.cap or not self.cap.isOpened():
            self._reconnect()
            return
        ret, frame = self.cap.read()
        if not ret:
            # Stream dropped — attempt silent reconnect
            print("\n  🔄  Camera stream lost, reconnecting…", end=" ", flush=True)
            if self._reconnect():
                print("✅  Reconnected.")
            else:
                print("⚠️  Could not reconnect.")
            return
        frame = cv2.flip(frame, 1)

        # Share latest frame with the analysis worker
        with self._frame_lock:
            self._frame = frame.copy()

        # Draw overlay computed by the worker
        with self._overlay_lock:
            overlay = dict(self._overlay)
        self._draw_overlay(frame, overlay)

        cv2.imshow("AI Mock Interview — Webcam", frame)
        cv2.waitKey(1)

    # ------------------------------------------------------------------ #
    # Worker thread: MediaPipe + FER  (NO cv2.imshow here)
    # ------------------------------------------------------------------ #

    def _analysis_worker(self):
        frame_index = 0
        while self.running:
            with self._frame_lock:
                frame = self._frame

            if frame is None:
                time.sleep(0.01)
                continue

            frame_index       += 1
            self.total_frames += 1
            h, w, _            = frame.shape

            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.holistic.process(rgb)

            # ---- Hand movement ----------------------------------------
            self._process_hand(results.left_hand_landmarks,  "left",  w, h)
            self._process_hand(results.right_hand_landmarks, "right", w, h)

            # ---- Eye contact (head-pose symmetry method) ---------------
            # Uses landmarks available in MediaPipe Holistic face mesh (0-467).
            # Iris landmarks (468+) are NOT present in Holistic — using them
            # caused IndexError fallback which passed every frame → 100%.
            #
            # Method: measure horizontal & vertical face symmetry.
            #   Horizontal — nose tip (1) should be centred between the two
            #                eye outer corners (33=left, 263=right).
            #   Vertical   — nose tip y should be between forehead (10) and
            #                chin (152), roughly in the middle third.
            #   Yaw check  — left ear (234) and right ear (454) distances to
            #                nose should be roughly equal (head not turned).
            eye_contact_now = False
            if results.face_landmarks:
                lm = results.face_landmarks.landmark
                try:
                    nose_x   = lm[1].x
                    nose_y   = lm[1].y
                    l_eye_x  = lm[33].x    # left eye outer corner
                    r_eye_x  = lm[263].x   # right eye outer corner
                    eye_c_x  = (l_eye_x + r_eye_x) / 2
                    eye_span = abs(r_eye_x - l_eye_x) + 1e-6

                    # How far is nose from eye centre, relative to eye span?
                    # <0.15 = nose is within 15% of centre = looking at camera
                    horiz_offset = abs(nose_x - eye_c_x) / eye_span

                    # Yaw check: ear-to-nose distances should be similar
                    l_ear_x  = lm[234].x
                    r_ear_x  = lm[454].x
                    l_dist   = abs(nose_x - l_ear_x)
                    r_dist   = abs(nose_x - r_ear_x)
                    ear_ratio = min(l_dist, r_dist) / (max(l_dist, r_dist) + 1e-6)
                    # ear_ratio close to 1.0 = head facing forward
                    # ear_ratio < 0.6 = head turned significantly sideways

                    # Vertical: nose should be in middle 60% of face height
                    top_y    = lm[10].y    # forehead
                    chin_y   = lm[152].y   # chin
                    face_h   = abs(chin_y - top_y) + 1e-6
                    nose_v   = (nose_y - top_y) / face_h
                    vert_ok  = 0.35 < nose_v < 0.75

                    eye_contact_now = (horiz_offset < 0.15 and
                                       ear_ratio    > 0.60 and
                                       vert_ok)
                except Exception:
                    eye_contact_now = False

                if eye_contact_now:
                    self.eye_contact_frames += 1

            # ---- Posture (visibility-gated, averaged landmarks) ---------
            # Only record when key landmarks are actually visible (score > 0.5).
            # When sitting, hips are often off-screen — using invisible landmarks
            # produces garbage angles that skew the posture reading.
            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                # Check visibility of nose, both shoulders, both hips
                key_lms = [lm[0], lm[11], lm[12], lm[23], lm[24]]
                if all(k.visibility > 0.4 for k in key_lms):
                    nose     = (lm[0].x  * w,  lm[0].y  * h)
                    shoulder = (((lm[11].x + lm[12].x) / 2) * w,
                                 ((lm[11].y + lm[12].y) / 2) * h)
                    hip      = (((lm[23].x + lm[24].x) / 2) * w,
                                 ((lm[23].y + lm[24].y) / 2) * h)
                    angle    = self._posture_angle(nose, shoulder, hip)
                    self.posture_readings.append(angle)
                elif results.pose_landmarks:
                    # Hips not visible — use shoulder-only lean (nose vs shoulders)
                    nose_lm     = lm[0]
                    l_sh, r_sh  = lm[11], lm[12]
                    if (nose_lm.visibility > 0.5 and
                            l_sh.visibility > 0.4 and r_sh.visibility > 0.4):
                        nose_pt  = (nose_lm.x * w, nose_lm.y * h)
                        sh_pt    = (((l_sh.x + r_sh.x) / 2) * w,
                                     ((l_sh.y + r_sh.y) / 2) * h)
                        # Estimate virtual hip point directly below shoulders
                        virt_hip = (sh_pt[0], sh_pt[1] + (h * 0.3))
                        angle    = self._posture_angle(nose_pt, sh_pt, virt_hip)
                        self.posture_readings.append(angle)

            # ---- Emotion (throttled, robust detection) -----------------
            # Run every 5 frames. Use detect_emotions() which returns a list
            # of face dicts with all 7 emotion scores — more reliable than
            # top_emotion() which silently returns None when face is blurry.
            if frame_index % 5 == 0:
                try:
                    faces = self.emotion_detector.detect_emotions(frame)
                    if faces:
                        # Use the largest face (closest to camera)
                        largest = max(faces, key=lambda f: f["box"][2] * f["box"][3])
                        scores  = largest["emotions"]
                        # Filter out scores below a minimum confidence
                        best_emo = max(scores, key=scores.get)
                        if scores[best_emo] > 0.15:   # at least 15% confidence
                            self.emotion_counts[best_emo] = self.emotion_counts.get(best_emo, 0) + 1
                except Exception:
                    pass

            # ---- Update overlay -----------------------------------------
            ec      = (self.eye_contact_frames / self.total_frames * 100) if self.total_frames else 0
            dom_emo = max(self.emotion_counts, key=self.emotion_counts.get) if self.emotion_counts else "—"
            posture = self._posture_label(np.mean(self.posture_readings)) if self.posture_readings else "—"
            with self._overlay_lock:
                self._overlay = {
                    "eye_contact":     ec,
                    "hand_motion":     self.hand_motion_score,
                    "posture":         posture,
                    "emotion":         dom_emo,
                    "frames":          self.total_frames,
                    "eye_contact_now": eye_contact_now,
                }

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _process_hand(self, landmarks, side, w, h):
        if not landmarks:
            return
        current = [(lm.x * w, lm.y * h) for lm in landmarks.landmark]
        prev    = self.prev_left_hand if side == "left" else self.prev_right_hand
        if prev is not None:
            self.hand_motion_score += sum(
                np.linalg.norm(np.array(c) - np.array(p))
                for c, p in zip(current, prev)
            )
        if side == "left":
            self.prev_left_hand  = current
        else:
            self.prev_right_hand = current

    @staticmethod
    def _posture_angle(nose, shoulder, hip):
        a, b, c = np.array(nose), np.array(shoulder), np.array(hip)
        ba, bc  = a - b, c - b
        cos     = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

    @staticmethod
    def _posture_label(angle):
        if   angle > 165: return "Good"
        elif angle > 150: return "Slight Slouch"
        else:             return "Bad Posture"

    def _draw_overlay(self, frame, overlay):
        if not overlay:
            return
        ec          = overlay.get("eye_contact", 0)
        hand        = overlay.get("hand_motion", 0)
        posture     = overlay.get("posture", "—")
        emotion     = overlay.get("emotion", "—")
        frames      = overlay.get("frames", 0)
        gaze_ok     = overlay.get("eye_contact_now", False)

        # Semi-transparent dark background strip
        strip = frame.copy()
        cv2.rectangle(strip, (0, 0), (300, 168), (0, 0, 0), -1)
        cv2.addWeighted(strip, 0.45, frame, 0.55, 0, frame)

        gaze_color = (0, 255, 80) if gaze_ok else (0, 80, 255)
        rows = [
            (f"Eye Contact : {ec:.1f}%",       gaze_color),
            (f"Hand Motion : {int(hand)}",      (0, 200, 255)),
            (f"Posture     : {posture}",         (255, 220, 0)),
            (f"Emotion     : {emotion}",         (255, 120, 220)),
            (f"Frames      : {frames}",          (150, 150, 150)),
        ]
        for i, (text, color) in enumerate(rows):
            cv2.putText(frame, text, (10, 26 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 2)

    def get_metrics(self):
        ec_pct  = (self.eye_contact_frames / self.total_frames * 100) if self.total_frames else 0
        avg_pos = float(np.mean(self.posture_readings)) if self.posture_readings else 0.0
        dom_emo = max(self.emotion_counts, key=self.emotion_counts.get) if self.emotion_counts else "neutral"
        return {
            "eye_contact_pct":   round(ec_pct, 2),
            "hand_motion_score": round(self.hand_motion_score, 2),
            "dominant_emotion":  dom_emo,
            "emotion_breakdown": dict(self.emotion_counts),
            "posture_label":     self._posture_label(avg_pos),
            "posture_avg_angle": round(avg_pos, 2),
            "total_frames":      self.total_frames,
        }


# ==========================
# AUDIO RECORDER
# ==========================

class AudioRecorder:

    def __init__(self):
        self.pa           = pyaudio.PyAudio()
        self.is_recording = False
        self._frames      = []
        self._stream      = None
        self._thread      = None

    def start(self):
        self._frames      = []
        self.is_recording = True
        self._stream = self.pa.open(
            format=AUDIO_FORMAT,
            channels=AUDIO_CHANNELS,
            rate=AUDIO_RATE,
            input=True,
            frames_per_buffer=AUDIO_CHUNK,
        )
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self.is_recording:
            data = self._stream.read(AUDIO_CHUNK, exception_on_overflow=False)
            self._frames.append(data)

    def stop(self) -> str:
        self.is_recording = False
        if self._thread:
            self._thread.join(timeout=2)
        self._stream.stop_stream()
        self._stream.close()
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        with wave.open(tmp.name, "wb") as wf:
            wf.setnchannels(AUDIO_CHANNELS)
            wf.setsampwidth(self.pa.get_sample_size(AUDIO_FORMAT))
            wf.setframerate(AUDIO_RATE)
            wf.writeframes(b"".join(self._frames))
        return tmp.name

    def close(self):
        self.pa.terminate()


# ==========================
# TRANSCRIBER
# ==========================

class Transcriber:
    """
    Local Whisper — loads WAV via soundfile to bypass ffmpeg (fixes WinError 2).
    """

    def __init__(self, model_size: str = "small"):
        print("  Loading Whisper model… ", end="", flush=True)
        self.model = whisper.load_model(model_size)
        print("done.")

    def transcribe(self, wav_path: str) -> str:
        try:
            import soundfile as sf
            audio, sr = sf.read(wav_path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != 16000:
                from scipy.signal import resample as sp_resample
                audio = sp_resample(audio, int(len(audio) * 16000 / sr)).astype(np.float32)
            if len(audio) < 1600:
                return "[No speech detected]"
            result = self.model.transcribe(audio, language="en", fp16=False)
            return result["text"].strip()
        except Exception as e:
            return f"[Transcription error: {e}]"
        finally:
            try:
                os.unlink(wav_path)
            except Exception:
                pass


# ==========================
# MOCK INTERVIEW SYSTEM
# ==========================

class MockInterviewSystem:

    EXP_DESCRIPTIONS = {
        "Beginner": "Theoretical knowledge, limited practical experience. Focus on fundamentals.",
        "Junior":   "1–2 years experience. Mix of fundamentals and practical scenarios.",
        "Mid":      "3–5 years experience. System design, trade-offs, real-world scenarios.",
        "Senior":   "5+ years experience. Architecture, scaling, complex problem-solving.",
    }
    DIFF_GUIDELINES = {
        "Easy":   "Basic understanding. Definitions and simple use cases.",
        "Medium": "Practical knowledge. Scenario-based questions with some depth.",
        "Hard":   "Deep expertise. System design, trade-off analysis, complex problems.",
    }
    MIX_MATRIX = {
        ("Beginner","Easy"):   "5 fundamental/conceptual questions",
        ("Beginner","Medium"): "4 fundamental + 1 practical scenario",
        ("Beginner","Hard"):   "3 fundamental + 2 practical scenario questions",
        ("Junior",  "Easy"):   "4 fundamental + 1 practical scenario",
        ("Junior",  "Medium"): "3 fundamental + 2 practical scenario questions",
        ("Junior",  "Hard"):   "2 fundamental + 3 practical scenario questions",
        ("Mid",     "Easy"):   "3 fundamental + 2 practical scenario questions",
        ("Mid",     "Medium"): "2 fundamental + 3 practical scenario questions",
        ("Mid",     "Hard"):   "1 fundamental + 2 system design + 2 complex scenario questions",
        ("Senior",  "Easy"):   "2 fundamental + 3 practical scenario questions",
        ("Senior",  "Medium"): "1 fundamental + 2 system design + 2 complex scenario questions",
        ("Senior",  "Hard"):   "1 fundamental + 2 system design + 2 architecture/scalability questions",
    }
    QUESTION_STYLE = {
        "Beginner": "Use 'What is...?', 'Explain the concept of...', 'Difference between X and Y?'",
        "Junior":   "Use 'How would you implement...?', 'Describe a situation where...?'",
        "Mid":      "Use 'Design a solution for...', 'Compare X and Y', 'Trade-offs between...?'",
        "Senior":   "Use 'Architect a system that...', 'How would you scale...?'",
    }

    def __init__(self):
        self.client           = OpenAI(api_key=API_KEY)
        self.job_position     = ""
        self.experience_level = ""
        self.difficulty       = ""
        self.questions        = []
        self.qa_data          = []
        self.camera_source    = 0   # default: local webcam

        self.webcam      = WebcamAnalyzer()
        self.recorder    = AudioRecorder()
        self.transcriber = Transcriber(model_size="base")

    # ------------------------------------------------------------------ #

    def collect_user_inputs(self):
        print("\n" + "="*50)
        print("       AI Mock Interview — Webcam Edition")
        print("="*50 + "\n")
        self.job_position     = input("Job Position          : ").strip()
        self.experience_level = input("Experience Level      : ").strip()
        self.difficulty       = input("Interview Difficulty  : ").strip()

        print("\nCamera Source:")
        print("  1 → Built-in / USB webcam")
        print("  2 → Phone camera (IP Webcam app)")
        choice = input("Select (1 or 2)         : ").strip()

        if choice == "2":
            print("\n  💡  In the IP Webcam app, tap 'Start server'.")
            print("      The URL looks like: http://192.168.x.x:8080/video")
            url = input("  Phone camera URL       : ").strip()
            self.camera_source = url
        else:
            self.camera_source = 0

        print("\n✅  Configuration saved.\n")

    # ------------------------------------------------------------------ #

    def generate_questions(self):
        exp_desc  = self.EXP_DESCRIPTIONS.get(self.experience_level, "Adjust appropriately.")
        diff_desc = self.DIFF_GUIDELINES.get(self.difficulty,       "Balance appropriately.")
        mix       = self.MIX_MATRIX.get(
                        (self.experience_level, self.difficulty),
                        "Mix of fundamental, practical, and design questions."
                    )
        q_style   = self.QUESTION_STYLE.get(self.experience_level, "Use appropriate technical questions.")

        prompt = f"""
You are an expert technical interviewer conducting a {self.difficulty} difficulty interview
for a {self.experience_level} level {self.job_position}.

CANDIDATE PROFILE:
- Job Position    : {self.job_position}
- Experience Level: {self.experience_level}
- Difficulty      : {self.difficulty}

EXPERIENCE LEVEL GUIDELINE : {exp_desc}
DIFFICULTY LEVEL GUIDELINE : {diff_desc}
QUESTION MIX REQUIREMENT   : Generate {mix}
QUESTION STYLE GUIDELINE   : {q_style}

TASK: Generate 5 highly relevant technical interview questions that PERFECTLY MATCH
the role, experience level, and difficulty. Questions should progressively increase in difficulty.

Return JSON ONLY:
{{
  "questions": ["Q1", "Q2", "Q3", "Q4", "Q5"]
}}
"""
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.4,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are an expert technical interviewer. Return only valid JSON."},
                {"role": "user",   "content": prompt},
            ],
        )
        self.questions = json.loads(response.choices[0].message.content)["questions"]
        print(f"✅  Generated {len(self.questions)} questions "
              f"({self.difficulty} / {self.experience_level} / {self.job_position})\n")

    # ------------------------------------------------------------------ #

    def conduct_interview(self):
        print("="*50)
        print("  WEBCAM INTERVIEW STARTING")
        print("  • Press  ENTER  to START  recording")
        print("  • Press  ENTER  again to  STOP")
        print("="*50 + "\n")

        self.webcam.open_camera(self.camera_source)

        for idx, question in enumerate(self.questions):
            print(f"\n── Question {idx+1} of {len(self.questions)} ──")
            print(f"  {question}\n")

            self._wait_for_enter("  [ Press ENTER to start answering ] ")

            self.webcam.start_recording()
            self.recorder.start()
            print("  🔴  Recording… (press ENTER to stop)\n")

            self._wait_for_enter("")

            wav_path       = self.recorder.stop()
            webcam_metrics = self.webcam.stop_recording()

            print("  ⏳  Transcribing…", end=" ", flush=True)
            answer = self.transcriber.transcribe(wav_path)
            print("done.\n")

            print(f"  📝  Transcribed:\n      \"{answer}\"\n")
            print(f"  👁  Eye Contact : {webcam_metrics['eye_contact_pct']}%")
            print(f"  🤚  Hand Motion : {webcam_metrics['hand_motion_score']}")
            print(f"  🧍  Posture     : {webcam_metrics['posture_label']}")
            print(f"  😐  Emotion     : {webcam_metrics['dominant_emotion']}\n")

            self.qa_data.append({
                "question":       question,
                "answer":         answer,
                "webcam_metrics": webcam_metrics,
            })

        self.webcam.close_camera()

    def _wait_for_enter(self, prompt: str):
        """
        Block on input() while continuously pumping the OpenCV display window.
        input() runs in a helper thread; the main thread handles cv2.imshow().
        """
        done = threading.Event()

        def _read():
            input(prompt)
            done.set()

        t = threading.Thread(target=_read, daemon=True)
        t.start()
        while not done.is_set():
            self.webcam.pump_display()
            time.sleep(0.01)
        t.join()

    # ------------------------------------------------------------------ #

    def save_interview_json(self):
        data = {
            "job_position":          self.job_position,
            "experience_level":      self.experience_level,
            "difficulty":            self.difficulty,
            "questions_and_answers": self.qa_data,
        }
        with open("interview_data.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        print("💾  Interview data saved → interview_data.json")

    # ------------------------------------------------------------------ #

    def generate_report(self):
        qa_summary = ""
        for i, item in enumerate(self.qa_data, 1):
            m = item["webcam_metrics"]
            qa_summary += f"""
Question {i}: {item['question']}
Answer      : {item['answer']}
Eye Contact : {m['eye_contact_pct']}%
Hand Motion : {m['hand_motion_score']}
Posture     : {m['posture_label']}  (avg angle {m['posture_avg_angle']}°)
Emotion     : {m['dominant_emotion']}  |  Breakdown: {m['emotion_breakdown']}
"""
        avg_eye  = round(np.mean([d["webcam_metrics"]["eye_contact_pct"]   for d in self.qa_data]), 2)
        avg_hand = round(np.mean([d["webcam_metrics"]["hand_motion_score"] for d in self.qa_data]), 2)
        all_emo  = {}
        for d in self.qa_data:
            for emo, cnt in d["webcam_metrics"]["emotion_breakdown"].items():
                all_emo[emo] = all_emo.get(emo, 0) + cnt
        dom_emo = max(all_emo, key=all_emo.get) if all_emo else "neutral"

        prompt = f"""
You are a senior technical interviewer evaluating a candidate's full mock interview.

CANDIDATE PROFILE:
- Job Position    : {self.job_position}
- Experience Level: {self.experience_level}
- Difficulty      : {self.difficulty}

OVERALL WEBCAM METRICS (averaged across all questions):
- Average Eye Contact : {avg_eye}%
- Average Hand Motion : {avg_hand}
- Dominant Emotion    : {dom_emo}
- All Emotions Seen   : {all_emo}

DETAILED Q&A WITH PER-QUESTION WEBCAM DATA:
{qa_summary}

EVALUATION CRITERIA AND WEIGHTS:
1. Technical Knowledge   40% — accuracy, depth, relevance
2. Confidence            20% — eye contact %, emotion, directness of answers
3. Communication Clarity 20% — structure, conciseness, articulation
4. Body Language         10% — posture quality, hand gesture usage
5. Emotional Composure   10% — emotion consistency across questions

SCORING RULES:
- Be lenient for Beginner level or Easy difficulty
- Adjust all expectations to {self.experience_level} level

REPORT STRUCTURE (use clear section headings):
1. Technical Knowledge Review
2. Communication Clarity
3. Confidence Assessment
4. Body Language Analysis
5. Emotional Composure
6. Key Strengths
7. Areas for Improvement
8. Final Score (X / 10 with weighted breakdown)
"""
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.3,
            messages=[{"role": "user", "content": prompt}],
        )
        report = response.choices[0].message.content

        with open("interview_report.txt", "w", encoding="utf-8") as f:
            f.write(report)

        print("\n" + "="*50)
        print("         INTERVIEW EVALUATION REPORT")
        print("="*50)
        print(report)
        print("\n📄  Report saved → interview_report.txt")


# ==========================
# MAIN
# ==========================

def main():
    system = MockInterviewSystem()
    try:
        system.collect_user_inputs()
        system.generate_questions()
        system.conduct_interview()
        system.save_interview_json()
        system.generate_report()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interview interrupted.")
    finally:
        system.recorder.close()


if __name__ == "__main__":
    main()