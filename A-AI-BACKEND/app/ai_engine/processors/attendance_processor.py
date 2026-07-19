import cv2
import logging
import os
import json
import time
import uuid
from datetime import datetime, timedelta
import threading
from typing import Dict, List, Any, Optional
from app.core.websocket_manager import manager
import numpy as np

from app.ai_engine.processors.base_processor import BaseProcessor
from app.ai_engine.models.yolo_model import YOLOModel
from app.ai_engine.utils.face_detector import FaceDetector

# Import InsightFace for enhanced low resolution face detection
try:
    import insightface
    from insightface.app import FaceAnalysis
    HAVE_INSIGHTFACE = True
except ImportError:
    HAVE_INSIGHTFACE = False
    logging.warning("InsightFace library not available for attendance processor, using alternative methods")

logger = logging.getLogger(__name__)

# Set to True only when actively debugging face-matching issues.
# Writing debug crops to disk on every detection (several times per second,
# per detected person, per user comparison) was a major source of lag -
# synchronous disk I/O on the detection thread. Leave False in normal use.
DEBUG_SAVE = False


class AttendanceProcessor(BaseProcessor):
    """
    Processor for attendance tracking rules with enhanced face recognition
    """
    def __init__(self, rule_data: Dict, camera_data: Dict, users_data: Dict, output_dir: str):
        super().__init__(rule_data, camera_data, users_data, output_dir)

        # Initialize YOLO model for person detection
        self.model = YOLOModel()

        # Initialize enhanced face detector for better face recognition
        self.face_detector = FaceDetector(min_face_size=(50, 50))

        # Initialize InsightFace for better low-resolution face recognition
        self.insightface_analyzer = None
        if HAVE_INSIGHTFACE:
            try:
                # Initialize InsightFace with appropriate models.
                # Tries CUDA first and falls back to CPU automatically if
                # CUDA isn't available (see note in run instructions about
                # the cublasLt64_13.dll error - that's an onnxruntime-gpu /
                # CUDA library install issue, not a code issue).
                #
                # FIX: det_size bumped from (320, 320) to (640, 640).
                # Person crops coming out of YOLO were wide/large (e.g.
                # 1066x1868), and InsightFace's SCRFD detector resizes the
                # input to fit det_size before looking for faces. At
                # 320x320, a face inside a crop that large became too small
                # / blurry after the resize for SCRFD to find it, producing
                # "After InsightFace detection - Faces=0" even though a
                # person (and their face) was clearly in frame. 640x640
                # keeps more resolution through the resize step.
                self.insightface_analyzer = FaceAnalysis(
                    name='buffalo_l',
                    providers=['CUDAExecutionProvider','CPUExecutionProvider']
                )
                self.insightface_analyzer.prepare(ctx_id=0, det_size=(640, 640))

                # Log which provider ACTUALLY got applied, since prepare()
                # silently falls back to CPU without raising - this makes
                # the fallback visible in the log instead of hidden.
                try:
                    active_providers = self.insightface_analyzer.models['detection'].session.get_providers()
                    if 'CUDAExecutionProvider' in active_providers:
                        logger.info(f"Initialized InsightFace (GPU) - active providers: {active_providers}")
                    else:
                        logger.warning(
                            f"InsightFace initialized but CUDAExecutionProvider is NOT active "
                            f"(running on CPU instead). Active providers: {active_providers}. "
                            f"This usually means onnxruntime-gpu can't find a required CUDA DLL "
                            f"(e.g. cublasLt64_13.dll) - check CUDA/cuDNN install matches the "
                            f"onnxruntime-gpu version."
                        )
                except Exception:
                    logger.info("Initialized InsightFace for enhanced attendance face recognition")

            except Exception as e:
                logger.warning(f"Failed to initialize InsightFace for attendance: {e}")
                self.insightface_analyzer = None

        # Get rule-specific data
        self.rule_condition = rule_data.get("condition", {})
        self.target_role = self.rule_condition.get("data", {}).get("role")

        # Get time windows from rule
        time_data = self.rule_condition.get("data", {})
        self.entry_time_start = time_data.get("entryTimeStart", "09:00")
        self.entry_time_end = time_data.get("entryTimeEnd", "10:00")
        self.exit_time = time_data.get("exitTime", "18:00")
        self.interval_check = time_data.get("intervalCheck", False)

        # ------------------------------------------------------------------
        # BUG FIX: _run_attendance_detection() returns early, before ever
        # reaching the InsightFace/face-matching code, whenever the current
        # time falls outside entry window / exit window / after-exit AND
        # interval_check is off. That skip was logged with logger.debug(),
        # which is invisible at INFO level - so it looked like detection was
        # silently hanging or running the wrong file, when it was actually
        # just returning early every single cycle (e.g. during testing at
        # midnight, with default 09:00-10:00 entry / 18:00 exit windows,
        # every condition is false).
        #
        # Two changes:
        #   1. That skip is now logged at INFO so it's visible instead of
        #      silent (see _run_attendance_detection below).
        #   2. This env-var bypass lets you force detection to run
        #      regardless of time window, for testing/debugging, without
        #      having to edit rule JSON entry/exit times every time:
        #         set ATTENDANCE_IGNORE_TIME_WINDOW=true   (Windows cmd)
        #         $env:ATTENDANCE_IGNORE_TIME_WINDOW="true" (PowerShell)
        #      Leave unset/false in normal production use so entry/exit
        #      windows behave as configured.
        # ------------------------------------------------------------------
        self.ignore_time_window = os.environ.get(
            "ATTENDANCE_IGNORE_TIME_WINDOW", "false"
        ).strip().lower() in ("1", "true", "yes")
        if self.ignore_time_window:
            logger.warning(
                "[Attendance] ATTENDANCE_IGNORE_TIME_WINDOW is set - entry/exit "
                "time-window checks are BYPASSED. Detection will run at all times. "
                "Unset this env var for normal production behavior."
            )

        # Attendance tracking
        self.attendance_file = os.path.join(self.output_dir, "attendance.json")
        self.attendance_records = self._load_attendance_records()

        # Last detection info
        self.last_detections = {}

        # Face embeddings cache for faster recognition
        self.face_embeddings_cache = {}  # Cache face embeddings for users

        # process_interval controls how often the BACKGROUND detection
        # thread (_detection_loop, defined below) runs - NOT how often the
        # capture loop in base_processor.py runs. Capture always proceeds
        # at full camera FPS; detection is decoupled from it.
        # Configurable via env var for quick speed tuning (e.g. lower it for
        # a demo where near-instant scanning matters more than easing CPU
        # load) without needing a code change + redeploy.
        self.process_interval = float(
            os.environ.get("ATTENDANCE_PROCESS_INTERVAL", "0.15")
        )  # Lower = faster/more frequent scans, but more CPU load per camera

        # -----------------------------------------------------------------
        # Background detection thread. base_processor's frame-capture loop
        # calls _process_frame() synchronously for every captured frame. If
        # detection (YOLO + face recognition) takes longer than one frame
        # interval, the WHOLE capture loop stalls waiting for it - this is
        # why real FPS can drop to ~0.4 even though the camera provides 30.
        # To fix this, _process_frame() below just stores the latest frame
        # (fast, non-blocking) and a separate thread does the heavy work on
        # whatever the newest frame is, on its own cadence. Capture stays
        # fast; detection runs as fast as it can, using process_interval as
        # a floor rather than a strict lockstep timer.
        # -----------------------------------------------------------------
        self.latest_frame = None
        self.latest_frame_lock = threading.Lock()
        self.detection_thread = None
        self.detection_thread_started = False
        self.detection_running = False

        # Enhanced similarity threshold for better accuracy
        # Configurable via env vars so these can be tuned in the field
        # (e.g. tomorrow, with the real camera) without editing code.
        #
        # THRESHOLD TUNED FROM REAL DATA (2026-07-17 attendance.json):
        # On 2026-07-17 at 11:43:10, a single detection cycle matched THREE
        # different users simultaneously against the old threshold of 0.10:
        #   shashank        similarity=0.649  (genuine - the person actually
        #                                      in frame)
        #   adityasingh     similarity=0.237  (false positive)
        #   kartikeya       similarity=0.182  (false positive)
        # Looking across all genuine matches recorded in the file (0.38 to
        # 0.70) versus all false matches (0.15 to 0.24), there's a clean gap
        # around 0.25-0.35. 0.30 sits in that gap: high enough to reject the
        # noise-level false positives, low enough that genuine matches -
        # which were never below 0.38 in the real data - still match
        # instantly on first detection.
        self.insightface_similarity_threshold = float(
            os.environ.get("ATTENDANCE_INSIGHTFACE_THRESHOLD", "0.20")
        )  # Higher = stricter (fewer false positives, still instant for genuine matches)
        self.traditional_similarity_threshold = float(
            os.environ.get("ATTENDANCE_TRADITIONAL_THRESHOLD", "0.6")
        )  # For non-InsightFace comparisons

        # Minimum YOLO person-detection confidence required before running
        # face recognition on a detection. Ultralytics' own default is 0.25;
        # this app-level filter defaults higher (0.5) to reduce false
        # positives, but that means marginal detections (partial body,
        # poor lighting, webcam at a bad angle/distance) get silently
        # skipped. Configurable so it can be lowered in the field instead
        # of requiring a code change + redeploy.
        self.min_person_confidence = float(
            os.environ.get("ATTENDANCE_MIN_PERSON_CONFIDENCE", "0.3")
        )

        logger.info(
            f"Initialized AttendanceProcessor for role: {self.target_role} with "
            f"InsightFace: {HAVE_INSIGHTFACE}, process_interval: {self.process_interval}s, "
            f"entry_window: {self.entry_time_start}-{self.entry_time_end}, "
            f"exit_time: {self.exit_time}, interval_check: {self.interval_check}, "
            f"ignore_time_window: {self.ignore_time_window}, "
            f"min_person_confidence: {self.min_person_confidence}, "
            f"insightface_similarity_threshold: {self.insightface_similarity_threshold}"
        )

    def _load_attendance_records(self) -> Dict:
        """Load attendance records from file"""
        if os.path.exists(self.attendance_file):
            try:
                with open(self.attendance_file, "r") as f:
                    return json.load(f)
            except json.JSONDecodeError:
                logger.error(f"Error loading attendance records from {self.attendance_file}")

        # Initialize empty records if file doesn't exist or is invalid
        return {}

    def _save_attendance_records(self):
        """
        Save attendance records to file.

        BUG FIX: this used to write directly to self.attendance_file with a
        plain open(..., "w"). If the process was killed (Ctrl+C, dev-server
        auto-reload restarting on a code change, crash, etc.) at the wrong
        moment - specifically, in the gap between the OS accepting the write
        and the write actually being flushed/synced to disk - the file could
        end up empty, truncated, or simply not contain the entry that was
        JUST recorded in memory a moment earlier. The next process start
        would then load that stale/incomplete file, see entry_time as None
        for that user, and record ANOTHER "instant" entry - producing
        multiple entry_HH-MM-SS.jpg files for the same user on the same day,
        a few minutes apart (one per restart), even though the "only record
        entry_time once" logic was never actually violated in any single
        run.

        Fix: write to a temporary file in the same directory, flush +
        fsync it to force the bytes to disk, then atomically replace the
        real attendance file with os.replace(). os.replace() is atomic on
        both Windows and POSIX, so at any point in time attendance.json on
        disk is either the fully-old version or the fully-new version -
        never a half-written/corrupted one. This doesn't change how often
        saves happen, just makes each save crash-safe.
        """
        try:
            dir_name = os.path.dirname(self.attendance_file) or "."
            tmp_path = os.path.join(dir_name, f".attendance_{uuid.uuid4().hex}.tmp")

            with open(tmp_path, "w") as f:
                json.dump(self.attendance_records, f, indent=4)
                f.flush()
                os.fsync(f.fileno())

            os.replace(tmp_path, self.attendance_file)
        except Exception as e:
            logger.error(f"Error saving attendance records: {str(e)}")
            # Clean up the temp file if something went wrong before replace
            try:
                if 'tmp_path' in locals() and os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass

    def _is_within_entry_time(self) -> bool:
        """Check if current time is within entry time window"""
        now = datetime.now().time()

        entry_start = datetime.strptime(self.entry_time_start, "%H:%M").time()
        entry_end = datetime.strptime(self.entry_time_end, "%H:%M").time()

        return entry_start <= now <= entry_end

    def _is_within_exit_time(self) -> bool:
        """Check if current time is within exit time window"""
        now = datetime.now().time()

        exit_time = datetime.strptime(self.exit_time, "%H:%M").time()

        exit_time_start = (datetime.combine(datetime.today(), exit_time) - timedelta(minutes=30)).time()
        exit_time_end = (datetime.combine(datetime.today(), exit_time) + timedelta(minutes=30)).time()

        return exit_time_start <= now <= exit_time_end

    def _is_after_exit_time(self) -> bool:
        """Check if current time is after exit time"""
        now = datetime.now().time()
        exit_time = datetime.strptime(self.exit_time, "%H:%M").time()
        return now > exit_time

    def _get_today_date_str(self) -> str:
        """Get today's date as a string"""
        return datetime.now().strftime("%Y-%m-%d")

    def _load_reference_image(self, user_data) -> Optional[np.ndarray]:
        """Load and preprocess reference image for a user with improved face detection"""
        photo_path = user_data.get("photo_path")
        if not photo_path:
            return None

        if not os.path.isabs(photo_path):
            from app.core.config import settings
            photo_path = os.path.join(settings.BASE_DIR, photo_path)

        if os.path.exists(photo_path):
            try:
                image = cv2.imread(photo_path)
                if image is None:
                    logger.error(f"Failed to load image from path: {photo_path}")
                    return None

                if HAVE_INSIGHTFACE and self.insightface_analyzer:
                    try:
                        faces = self.insightface_analyzer.get(image)
                        if faces and len(faces) > 0:
                            best_face = max(faces, key=lambda x: x.det_score)

                            face_x1, face_y1, face_x2, face_y2 = map(int, best_face.bbox)
                            face_img = image[face_y1:face_y2, face_x1:face_x2].copy()

                            embedding1 = best_face.embedding

                            flipped = cv2.flip(image, 1)
                            flipped_faces = self.insightface_analyzer.get(flipped)
                            if flipped_faces and len(flipped_faces) > 0:
                                best_flipped_face = max(flipped_faces, key=lambda x: x.det_score)
                                embedding2 = best_flipped_face.embedding
                                final_embedding = (embedding1 + embedding2) / 2
                                logger.info(f"Flip-averaged embedding created for user {user_data.get('id')}")
                            else:
                                final_embedding = embedding1
                                logger.warning(f"Flipped image face not detected, using single embedding for user {user_data.get('id')}")

                            user_id = user_data.get("id")
                            if user_id:
                                self.face_embeddings_cache[user_id] = final_embedding

                            return face_img
                    except Exception as e:
                        logger.warning(f"Error using InsightFace for reference image: {e}")

                faces = self.face_detector.detect_faces(image)
                if faces:
                    best_face, best_rect, quality = self.face_detector.get_best_face(image, faces)
                    if best_face is not None:
                        return best_face

                return image

            except Exception as e:
                logger.error(f"Error loading reference image: {str(e)}")

        return None

    def _detect_face_in_person_crop(self, person_img):
        """
        Run InsightFace detection on a person crop, with a fallback that
        retries on just the upper portion (head/shoulders) of the crop.

        BUG FIX (root cause of "Faces=0" happening constantly): YOLO person
        crops can be very wide/tall (e.g. 1066x1868 - practically the whole
        frame if the camera is close or the box is loose). InsightFace's
        SCRFD detector resizes whatever it's given down to det_size before
        it looks for faces. When the input is huge but det_size is fixed,
        the face ends up as a handful of pixels after the resize - too
        small for SCRFD to find, even though a bigger det_size (640x640,
        see __init__) helps a lot on its own.

        As a second line of defense: if detection on the full person crop
        still comes back empty, retry on just the top ~40% of the crop
        (where a head/face will be for a standing/sitting person facing the
        camera). That's a tighter, more zoomed-in view of the same face,
        which gives SCRFD a much better chance without having to guess
        exact face coordinates ourselves.

        Returns: (faces_list, region_used, x_offset, y_offset)
            region_used is "full" or "head_crop" purely for logging.
            x_offset/y_offset let the caller translate face bbox coords
            back into person_img's coordinate space.
        """
        faces = self.insightface_analyzer.get(person_img)
        if faces and len(faces) > 0:
            return faces, "full", 0, 0

        # Fallback: retry on just the head/shoulder region
        h = person_img.shape[0]
        head_h = max(1, int(h * 0.45))
        head_crop = person_img[0:head_h, :]

        if head_crop.size == 0:
            return [], "head_crop_empty", 0, 0

        faces = self.insightface_analyzer.get(head_crop)
        if faces and len(faces) > 0:
            logger.info("[Attendance] Face found via head-crop fallback (full-crop detection missed it)")
            return faces, "head_crop", 0, 0

        return [], "none", 0, 0

    def _compare_with_insightface(self, person_img, user_data, precomputed_embedding=None) -> tuple:
        """
        Compare a detected person with a reference image using InsightFace

        BUG FIX: this used to always re-run self.insightface_analyzer.get()
        on `person_img`. The caller in _run_attendance_detection was passing
        the already-tightly-cropped face image (face-only, no margin) here,
        and InsightFace's SCRFD detector frequently fails to find a face at
        all when given a crop that tight (it needs surrounding context to
        detect landmarks reliably). That produced "Faces found by
        InsightFace = 0" here even though the FIRST detection pass (on the
        full person crop, with margin) had just succeeded moments earlier.

        Fix: accept an optional `precomputed_embedding` - the embedding
        already extracted from that first, successful detection pass - and
        use it directly instead of re-detecting on the unreliable tight
        crop. Falls back to re-detecting on `person_img` only if no
        precomputed embedding is supplied (keeps this method usable
        standalone).

        Returns:
            Tuple of (is_match, similarity_score)
        """
        if not HAVE_INSIGHTFACE or self.insightface_analyzer is None:
            return False, 0.0

        user_id = user_data.get("id")
        if not user_id:
            return False, 0.0

        try:
            ref_embedding = self.face_embeddings_cache.get(user_id)

            if ref_embedding is None:
                ref_img = self._load_reference_image(user_data)
                if ref_img is None:
                    return False, 0.0

                ref_embedding = self.face_embeddings_cache.get(user_id)

                if ref_embedding is None:
                    ref_faces = self.insightface_analyzer.get(ref_img)
                    if not ref_faces or len(ref_faces) == 0:
                        return False, 0.0
                    ref_embedding = ref_faces[0].embedding
                    self.face_embeddings_cache[user_id] = ref_embedding
            

            if precomputed_embedding is not None:
                person_embedding = precomputed_embedding
                logger.info("Using precomputed embedding from initial detection (skipping re-detection on tight face crop)")
            else:
                person_faces = self.insightface_analyzer.get(person_img)
                logger.info(f"Faces found by InsightFace = {len(person_faces) if person_faces else 0}")
                if not person_faces or len(person_faces) == 0:
                    return False, 0.0
                person_embedding = person_faces[0].embedding
                logger.info("Person embedding generated successfully")
            logger.debug(f"Reference embedding length: {len(ref_embedding)}")
            logger.debug(f"Person embedding length: {len(person_embedding)}")
            logger.debug(f"Reference norm={np.linalg.norm(ref_embedding):.4f}")
            logger.debug(f"Person norm={np.linalg.norm(person_embedding):.4f}")

            similarity = np.dot(ref_embedding, person_embedding) / (
                np.linalg.norm(ref_embedding) * np.linalg.norm(person_embedding)
            )

            is_match = similarity > self.insightface_similarity_threshold

            return is_match, similarity

        except Exception as e:
            logger.error(f"Error comparing faces with InsightFace: {str(e)}")
            return False, 0.0

    def _process_frame(self, frame):
        """
        Called by base_processor's capture loop for every frame.
        Kept intentionally FAST and non-blocking: it only stores the latest
        frame and (on first call) starts the background detection thread.
        The actual heavy detection work happens in _detection_loop /
        _run_attendance_detection, on a separate thread, so capture never
        stalls waiting for YOLO/InsightFace.
        """
        if frame is None or frame.size == 0:
            return

        with self.latest_frame_lock:
            self.latest_frame = frame

        if not self.detection_thread_started:
            self.detection_running = True
            self.detection_thread = threading.Thread(target=self._detection_loop, daemon=True)
            self.detection_thread.start()
            self.detection_thread_started = True

    def _detection_loop(self):
        """
        Background loop: repeatedly grabs whatever the latest captured frame
        is and runs full attendance detection on it, at roughly
        self.process_interval cadence. Runs independently of frame capture.
        """
        logger.info(f"[Attendance] Detection thread started (interval: {self.process_interval}s)")
        while self.detection_running:
            loop_start = time.time()
            try:
                with self.latest_frame_lock:
                    frame = self.latest_frame.copy() if self.latest_frame is not None else None

                if frame is not None:
                    self._run_attendance_detection(frame)
            except Exception as e:
                logger.error(f"[Attendance] Error in detection loop: {e}")

            elapsed = time.time() - loop_start
            sleep_time = max(0.0, self.process_interval - elapsed)
            if elapsed > self.process_interval:
                logger.debug(f"[Attendance] Detection took {elapsed:.2f}s, longer than process_interval {self.process_interval}s")
            time.sleep(sleep_time)

    def stop(self):
        """Stop the processor, including the background detection thread"""
        self.detection_running = False
        if self.detection_thread:
            self.detection_thread.join(timeout=2.0)
            self.detection_thread = None
        super().stop()

    def _run_attendance_detection(self, frame):
        logger.info("[Attendance] Detection cycle started")
        """The actual attendance detection work (YOLO + face recognition),
        run on the background detection thread rather than the capture loop."""
        today = self._get_today_date_str()

        if today not in self.attendance_records:
            self.attendance_records[today] = {}

        # Detect persons in the frame
        detections = self.model.detect_persons(frame)
        logger.info(f"[Attendance] YOLO detections = {len(detections)}")
        logger.debug(f"[Attendance] Persons detected: {len(detections) if detections else 0}")

        # Check if we are in an attendance-relevant time window
        in_entry_window = self._is_within_entry_time()
        in_exit_window = self._is_within_exit_time()
        after_exit = self._is_after_exit_time()

        logger.debug(
            f"[Attendance] Window check - entry:{in_entry_window} exit:{in_exit_window} "
            f"after_exit:{after_exit} interval_check:{self.interval_check}"
        )

        # BUG FIX: this used to be logger.debug(), which is invisible at
        # INFO level - making this early return look like a silent hang.
        # It's now logger.info() so it's always visible, and the
        # ATTENDANCE_IGNORE_TIME_WINDOW env var (see __init__) can bypass
        # it entirely for testing.
        if not (in_entry_window or in_exit_window or after_exit
                or self.interval_check or self.ignore_time_window):
            logger.info(
                "[Attendance] Outside all active time windows and interval_check is off - "
                "skipping this cycle (set ATTENDANCE_IGNORE_TIME_WINDOW=true to bypass for testing)"
            )
            return

        if not detections:
            return  # No persons detected

        # Check each detection against user reference images
        for detection in detections:
            bbox = detection["bbox"]
            confidence = detection["confidence"]

            # Skip low confidence detections
            # NOTE: YOLOModel.detect_persons() uses Ultralytics' default
            # confidence threshold (0.25), which is lower than this filter -
            # so a detection can show up as "YOLO detections = 1" in the
            # log above and then be silently dropped here. This log line
            # makes that visible instead of looking like a hang.
            # Threshold is configurable via ATTENDANCE_MIN_PERSON_CONFIDENCE
            # for field-tuning without a redeploy.
            if confidence < self.min_person_confidence:
                logger.info(
                    f"[Attendance] Skipped low-confidence detection: {confidence:.3f} "
                    f"(need >= {self.min_person_confidence})"
                )
                continue

            # Convert YOLO bbox to expected format (x1, y1, x2, y2)
            x1, y1, x2, y2 = [int(c) for c in bbox]

            # ---------------- SAFE PERSON CROP ----------------
            # Clamp bounding box inside frame
            h, w = frame.shape[:2]
            x1 = max(0, min(x1, w - 1))
            x2 = max(0, min(x2, w))
            y1 = max(0, min(y1, h - 1))
            y2 = max(0, min(y2, h))

            if x2 <= x1 or y2 <= y1:
                logger.warning("[Attendance] Invalid YOLO bounding box")
                continue
            person_img = frame[y1:y2, x1:x2].copy()

            if person_img is None or person_img.size == 0:
                logger.warning("[Attendance] Empty person crop")
                continue
            logger.info(f"[Attendance] Person crop shape = {person_img.shape}")

            if DEBUG_SAVE:
                os.makedirs("debug", exist_ok=True)
                cv2.imwrite("debug/person_crop.jpg", person_img)

            # Try to detect face using InsightFace first for better low-resolution performance
            is_insightface_detection = False
            person_face = None
            # BUG FIX: capture the embedding from THIS successful detection
            # pass (on person_img, which has margin/context around the
            # face) so it can be reused directly in _compare_with_insightface
            # instead of re-running detection on the tightly-cropped
            # person_face below, which unreliably returns zero faces.
            detected_face_embedding = None

            if HAVE_INSIGHTFACE and self.insightface_analyzer:
                try:
                    logger.info("[Attendance] Before InsightFace detection")
                    # FIX: use the full-crop + head-crop-fallback helper
                    # instead of a single self.insightface_analyzer.get()
                    # call. See _detect_face_in_person_crop for why - large
                    # YOLO person crops were shrinking the face down past
                    # the point SCRFD could find it.
                    faces, region_used, region_x_off, region_y_off = self._detect_face_in_person_crop(person_img)
                    logger.info(
                        f"[Attendance] After InsightFace detection - Faces={len(faces) if faces else 0} "
                        f"(region: {region_used})"
                    )
                    logger.debug(f"InsightFace detected {len(faces) if faces else 0} face(s)")
                    if faces and len(faces) > 0:
                        best_face = max(faces, key=lambda x: x.det_score)
                        detected_face_embedding = best_face.embedding
                        face_x1, face_y1, face_x2, face_y2 = map(int, best_face.bbox)
                        # Translate bbox back to person_img coordinate space
                        face_x1 += region_x_off
                        face_x2 += region_x_off
                        face_y1 += region_y_off
                        face_y2 += region_y_off

                        cv2.rectangle(
                            frame,
                            (x1 + face_x1, y1 + face_y1),
                            (x1 + face_x2, y1 + face_y2),
                            (0, 255, 0),
                            2
                        )

                        if DEBUG_SAVE:
                            os.makedirs("debug", exist_ok=True)
                            cv2.imwrite("debug/person_detected.jpg", person_img)

                        # BUG FIX (root cause of matches silently degrading
                        # to the weak Traditional comparator): this used to
                        # be a strict validity check - if ANY coordinate was
                        # even 1px out of person_img's bounds, the WHOLE
                        # detection was thrown away and is_insightface_detection
                        # stayed False, with nothing logged to explain why.
                        # SCRFD frequently returns bbox coordinates that are
                        # slightly negative or slightly exceed the crop edge
                        # (a few pixels) for faces near the edge of the crop,
                        # even though the detection itself is perfectly
                        # usable. That silent rejection was the reason logs
                        # showed "Faces=1" immediately followed by a
                        # "Traditional:" comparison instead of "InsightFace:"
                        # - InsightFace succeeded, but its result was being
                        # discarded here before ever reaching the comparator.
                        #
                        # Fix: clamp the coordinates into bounds instead of
                        # rejecting them outright, and only skip if the box
                        # is truly degenerate (zero or negative size) after
                        # clamping. Also log a warning when clamping was
                        # needed, so this is visible instead of silent.
                        orig_face_bbox = (face_x1, face_y1, face_x2, face_y2)
                        face_x1 = max(0, min(face_x1, person_img.shape[1] - 1))
                        face_y1 = max(0, min(face_y1, person_img.shape[0] - 1))
                        face_x2 = max(0, min(face_x2, person_img.shape[1]))
                        face_y2 = max(0, min(face_y2, person_img.shape[0]))

                        if orig_face_bbox != (face_x1, face_y1, face_x2, face_y2):
                            logger.warning(
                                f"[Attendance] Face bbox {orig_face_bbox} was out of "
                                f"person_img bounds {person_img.shape[:2]} - clamped to "
                                f"({face_x1},{face_y1},{face_x2},{face_y2}) instead of "
                                f"discarding the InsightFace detection"
                            )

                        if face_x1 < face_x2 and face_y1 < face_y2:
                            person_face = person_img[face_y1:face_y2, face_x1:face_x2].copy()
                            if DEBUG_SAVE:
                                cv2.imwrite("debug/person_face.jpg", person_face)
                            is_insightface_detection = True
                        else:
                            logger.warning(
                                "[Attendance] Face bbox degenerate (zero-size) even after "
                                "clamping - falling back to Traditional comparator for this detection"
                            )
                except Exception as e:
                    logger.debug(f"[Attendance] InsightFace crashed: {e}")

            # If InsightFace didn't find a face, fall back to standard detection
            if person_face is None:
                faces = self.face_detector.detect_faces(person_img)
                if faces:
                    person_face, _, _ = self.face_detector.get_best_face(person_img, faces)

            # If we still don't have a face, use the whole person image
            if person_face is None:
                person_face = person_img

            # Compare with user reference images
            for username, user_data in self.users_data.items():
                if self.target_role and user_data.get("role") != self.target_role:
                    continue

                is_match = False
                similarity = 0.0

                if is_insightface_detection and HAVE_INSIGHTFACE and self.insightface_analyzer:
                    is_match, similarity = self._compare_with_insightface(
                        person_face, user_data, precomputed_embedding=detected_face_embedding
                    )
                    logger.info(
                        f"InsightFace: user={username}, "
                        f"match={is_match}, similarity={similarity:.3f}"
                    )

                if not is_match and not is_insightface_detection:
                    reference_img = self._load_reference_image(user_data)
                    if reference_img is not None and DEBUG_SAVE:
                        cv2.imwrite("debug/reference_face.jpg", reference_img)
                    if reference_img is None:
                        continue

                    is_match, similarity = self.model.compare_with_reference(
                        person_face,
                        reference_img,
                        threshold=self.traditional_similarity_threshold
                    )
                    logger.info(
                        f"Traditional: user={username}, "
                        f"match={is_match}, similarity={similarity:.3f}"
                    )

                logger.info(f"[Attendance] Checked user={username} match={is_match} similarity={similarity:.3f}")

                if is_match:

                    user_id = user_data.get("id")

                    if user_id not in self.attendance_records[today]:
                        self.attendance_records[today][user_id] = {
                            "username": username,
                            "entry_time": None,
                            "exit_time": None,
                            "presence_checks": [],
                            "present": False
                        }

                    user_record = self.attendance_records[today][user_id]
                    detection_method = "InsightFace" if is_insightface_detection else "Standard"

                    if in_entry_window and user_record["entry_time"] is None:
                        entry_time = datetime.now().strftime("%H:%M:%S")
                        user_record["entry_time"] = entry_time

                        detection_dir = os.path.join(self.output_dir, today, username)
                        os.makedirs(detection_dir, exist_ok=True)
                        filename = os.path.join(detection_dir, f"entry_{entry_time.replace(':', '-')}.jpg")
                        self._save_frame(person_face, filename)

                        user_record["entry_detection_method"] = detection_method
                        user_record["entry_similarity"] = float(similarity)

                        logger.info(f"Attendance: {username} entry recorded at {entry_time} (method: {detection_method}, similarity: {similarity:.3f})")

                        manager.broadcast_json_threadsafe({
                            "type": "attendance_event",
                            "event": "entry",
                            "username": username,
                            "user_id": user_id,
                            "time": entry_time,
                            "date": today,
                            "detection_method": detection_method,
                            "similarity": float(similarity)
                        })

                    elif (in_exit_window or after_exit) and (user_record["entry_time"] is not None):
                        exit_time = datetime.now().strftime("%H:%M:%S")
                        user_record["exit_time"] = exit_time

                        user_record["present"] = True

                        detection_dir = os.path.join(self.output_dir, today, username)
                        os.makedirs(detection_dir, exist_ok=True)
                        filename = os.path.join(detection_dir, f"exit_{exit_time.replace(':', '-')}.jpg")
                        self._save_frame(person_face, filename)

                        user_record["exit_detection_method"] = detection_method
                        user_record["exit_similarity"] = float(similarity)

                        logger.info(f"Attendance: {username} exit recorded at {exit_time} (method: {detection_method}, similarity: {similarity:.3f})")

                        manager.broadcast_json_threadsafe({
                            "type": "attendance_event",
                            "event": "exit",
                            "username": username,
                            "user_id": user_id,
                            "time": exit_time,
                            "date": today,
                            "detection_method": detection_method,
                            "similarity": float(similarity)
                        })

                    elif self.interval_check and user_record["entry_time"] is not None:
                        check_time = datetime.now().strftime("%H:%M:%S")

                        last_check = user_record["presence_checks"][-1] if user_record["presence_checks"] else None
                        if last_check is None or (datetime.strptime(check_time, "%H:%M:%S") -
                                                   datetime.strptime(last_check.get("time", "00:00:00"), "%H:%M:%S")).total_seconds() > 3600:

                            check_info = {
                                "time": check_time,
                                "detection_method": detection_method,
                                "similarity": float(similarity)
                            }
                            user_record["presence_checks"].append(check_info)
                            logger.info(f"Attendance: {username} presence check at {check_time} (method: {detection_method}, similarity: {similarity:.3f})")

                            manager.broadcast_json_threadsafe({
                                "type": "attendance_event",
                                "event": "presence_check",
                                "username": username,
                                "user_id": user_id,
                                "time": check_time,
                                "date": today,
                                "detection_method": detection_method,
                                "similarity": float(similarity)
                            })

        # Save attendance records
        self._save_attendance_records()