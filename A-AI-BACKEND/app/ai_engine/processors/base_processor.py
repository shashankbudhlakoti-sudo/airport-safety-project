import cv2
import logging
import os
import time
import warnings
import subprocess
import re
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, List, Any, Optional
import threading
import queue

import numpy as np

# Configure logging to suppress FFmpeg errors
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "panic"  # Suppress FFmpeg messages
logging.getLogger("libav").setLevel(logging.ERROR)  # Suppress libav messages

logger = logging.getLogger(__name__)

class BaseProcessor(ABC):
    """
    Base class for all rule processors
    """
    def __init__(self, rule_data: Dict, camera_data: Dict, users_data: Dict, output_dir: str):
        self.rule_data = rule_data
        self.camera_data = camera_data
        self.users_data = users_data
        self.output_dir = output_dir
        self.running = False
        self.last_process_time = 0
        
        # Performance optimization settings
        self.target_fps = 30  # Full target FPS to utilize available resources
        self.frame_interval = 1.0 / self.target_fps  # Time between frames
        self.skip_frames = 1  # Process every frame for highest quality
        self.frame_count = 0
        self.processed_frame_count = 0  # Track processed frames separately
        
        # ------------------------------------------------------------
        # Performance monitoring variables
        # NOTE: fps_count/fps_timer are used ONLY by _frame_processing_loop
        # for its own 5-second debug log. _connection_monitoring_loop uses
        # a SEPARATE counter (watchdog_fps_count) below. Previously both
        # loops shared self.fps_count/self.fps_timer, which caused a race
        # condition: _frame_processing_loop resets fps_count every 5s while
        # _connection_monitoring_loop only reads/resets it every 15s, so by
        # the time the monitoring loop read the value it had already been
        # zeroed out 2-3 times by the other thread - producing artificially
        # low "Current FPS" numbers in the logs (e.g. showing 0.13-0.20
        # even when actual capture was closer to 20-30 FPS). Keeping the
        # counters fully separate fixes this.
        # ------------------------------------------------------------
        self.fps_count = 0  # Counter for FPS calculation (frame_processing_loop only)
        self.fps_timer = time.time()  # Timer for FPS calculation (frame_processing_loop only)
        self.watchdog_fps_count = 0  # Counter for FPS calculation (connection_monitoring_loop only)
        self.processing_times = []  # Track recent processing times
        self.max_processing_times = 100  # Maximum number of times to track
        
        # Connection and frame handling
        self.cap = None
        self.last_frame = None
        self.process_lock = threading.Lock()
        self.frame_queue = queue.Queue(maxsize=5)  # Reduced buffer from 10 to 5 frames
        self.processing_thread = None
        self.monitoring_thread = None
        self.grabber_thread = None  # NEW: dedicated frame-grabbing thread (fix #2)
        self.last_error_time = 0  # Track when the last error occurred
        self.error_threshold = 5  # Minimum seconds between error logs
        
        # RTSP connection parameters
        # NOTE: Actual transport/timeout/reconnect options are now configured via the
        # OPENCV_FFMPEG_CAPTURE_OPTIONS environment variable (set in main.py), which is
        # the correct way to pass options to OpenCV's FFmpeg backend. Appending them as
        # fake query-string parameters on the RTSP URL (the old approach) does NOT work -
        # FFmpeg's RTSP demuxer does not parse rtsp_transport/buffer_size/etc. from the
        # URL, and doing so can corrupt the URL sent to the camera/server, contributing
        # to RTP sequence errors ("bad cseq") and dropped frames.
        self.rtsp_transport = "tcp"  # Use TCP for more reliable connection (informational only)
        self.reconnect_attempts = 0
        self.max_reconnect_attempts = 5
        self.reconnect_delay = 5  # seconds
        self.connection_watchdog_interval = 15  # Check connection every 15 seconds
        
        # Error tracking
        self.consecutive_errors = 0
        self.max_consecutive_errors = 10
        self.error_reset_time = time.time()
        
        # Frame optimization - DISABLED automatic downscaling
        self.downscale_factor = 1.0  # Always use full resolution
        self.max_width = 99999  # Effectively disable width constraint
        self.max_height = 99999  # Effectively disable height constraint
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
    
    def _connect_to_camera(self):
        """Connect to the camera stream with improved error handling"""
        try:
            # Release any existing capture before reconnecting - reconnecting
            # without releasing the old handle first is what was crashing on
            # DSHOW restart.
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
                time.sleep(0.5)

            rtsp_url = self.camera_data.get("rtsp_url")
            # Temporary webcam support for testing
            if rtsp_url == "webcam":
                logger.info("Using laptop webcam for testing")
                # MSMF is more stable than DSHOW across repeated reconnects
                self.cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
                if not self.cap.isOpened():
                    logger.warning("MSMF backend failed to open webcam, falling back to DSHOW")
                    self.cap.release()
                    self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            else:
                if not rtsp_url:
                    logger.error(f"No RTSP URL found for camera {self.camera_data.get('id')}")
                    return False

                self.cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)

            # Connect to the RTSP stream using the plain URL. Transport/timeout/reconnect
            # options are supplied via the OPENCV_FFMPEG_CAPTURE_OPTIONS environment
            # variable (set once, before cv2 is first imported, in main.py) rather than
            # being appended to the URL itself.

            # Set additional OpenCV parameters for better stream handling
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)

            if not self.cap.isOpened():
                self.reconnect_attempts += 1
                logger.error(f"Failed to connect to RTSP stream: {rtsp_url} (Attempt {self.reconnect_attempts}/{self.max_reconnect_attempts})")

                if self.reconnect_attempts >= self.max_reconnect_attempts:
                    logger.error(f"Max reconnection attempts reached for camera {self.camera_data.get('name')}")
                    return False

                time.sleep(self.reconnect_delay)
                return self._connect_to_camera()  # Recursive retry

            # Reset reconnect counter on successful connection
            self.reconnect_attempts = 0
            self.consecutive_errors = 0

            # Get camera FPS from the stream itself
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            if fps > 0 and fps < 100:  # Sanity check - FPS should be reasonable
                # Use full FPS as reported by the camera
                self.target_fps = fps  # Don't cap at 20 FPS anymore
                self.frame_interval = 1.0 / self.target_fps
                logger.info(f"Camera {self.camera_data.get('name')} reports {fps:.2f} FPS, using full rate")
            else:
                logger.info(f"Camera {self.camera_data.get('name')} reports invalid FPS: {fps}, using default {self.target_fps} FPS")

            # Get frame dimensions but don't downscale regardless of size
            width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            logger.info(f"Camera resolution: {width}x{height} - using full resolution")

            # Always use full resolution
            self.downscale_factor = 1.0

            logger.info(f"Successfully connected to camera: {self.camera_data.get('name')}")
            return True

        except Exception as e:
            logger.error(f"Error connecting to camera: {str(e)}")
            self.reconnect_attempts += 1

            if self.reconnect_attempts < self.max_reconnect_attempts:
                logger.info(f"Retrying connection in {self.reconnect_delay} seconds...")
                time.sleep(self.reconnect_delay)
                return self._connect_to_camera()  # Recursive retry

            return False

    # ------------------------------------------------------------------
    # FIX #2: Dedicated grabber loop.
    #
    # Previously, cap.read() was called synchronously inside _get_frame(),
    # which was itself only invoked from _frame_processing_loop on a timed
    # cadence. If processing (enhancement, detection scheduling, etc.) ever
    # took longer than one frame interval, the NEXT cap.read() would not
    # return a fresh frame - it would return whatever was still sitting in
    # FFmpeg/RTSP's internal buffer, which by then could be seconds old.
    # Over time this causes visible drift between the live camera feed and
    # what's being processed - especially noticeable on IP/RTSP cameras
    # since they continuously push a compressed stream regardless of
    # whether the consumer is keeping up (unlike local USB webcams).
    #
    # The fix: a dedicated thread reads frames as fast as the camera
    # provides them and always overwrites self.last_frame. Nothing is
    # queued - only the newest frame is ever kept. _get_frame() (used by
    # the processing loop) just returns a copy of whatever's newest,
    # instead of calling cap.read() itself.
    # ------------------------------------------------------------------
    def _grabber_loop(self):
        """Continuously grab frames as fast as possible, always keeping only
        the latest one. Prevents RTSP internal buffering from causing lag."""
        while self.running:
            try:
                if self.cap is None or not self.cap.isOpened():
                    if not self._connect_to_camera():
                        time.sleep(1.0)
                        continue

                ret, frame = self.cap.read()

                if not ret or frame is None or frame.size == 0:
                    self.consecutive_errors += 1

                    if self.consecutive_errors == 1 or self.consecutive_errors % 100 == 0:
                        logger.warning(
                            f"Failed to read valid frame from camera "
                            f"{self.camera_data.get('name')} (error #{self.consecutive_errors})"
                        )

                    if self.consecutive_errors >= self.max_consecutive_errors:
                        logger.warning(
                            f"Too many consecutive errors ({self.consecutive_errors}), "
                            f"reconnecting to camera {self.camera_data.get('name')}"
                        )
                        self._connect_to_camera()
                        self.consecutive_errors = 0

                    continue

                if self.consecutive_errors > 0:
                    self.consecutive_errors = 0

                self.frame_count += 1
                self.fps_count += 1
                self.watchdog_fps_count += 1

                with self.process_lock:
                    self.last_frame = frame  # always newest - nothing queued/stale

            except Exception as e:
                current_time = time.time()
                if current_time - self.last_error_time > self.error_threshold:
                    logger.error(f"Error in grabber loop: {str(e)}")
                    self.last_error_time = current_time

                if self.consecutive_errors >= self.max_consecutive_errors:
                    self._connect_to_camera()
                    self.consecutive_errors = 0

                time.sleep(0.05)

    def _get_frame(self):
        """Return a copy of the most recently grabbed frame (populated by
        _grabber_loop running on its own thread). Does not call cap.read()
        directly anymore - that happens continuously in the grabber loop
        so no stale/buffered frames accumulate."""
        with self.process_lock:
            if self.last_frame is None:
                return None
            return self.last_frame.copy()
    
    def _enhance_frame_quality(self, frame):
        """
        Enhance frame quality by adjusting brightness, contrast, and sharpness.
        Also fixes issues with partial blurriness by applying appropriate filters.

        FIX #1: Previously this used pure-Python for-loops over every row of
        the frame (both for the interlacing-detection diff calculation and
        the deinterlacing blend itself). For a 1080p frame that's ~1000+
        Python-level iterations per frame, each doing full-width array ops -
        this was a major bottleneck, especially on noisier IP camera feeds
        where the interlacing branch triggers often. Replaced with fully
        vectorized numpy operations that produce the same output.
        """
        if frame is None or frame.size == 0:
            return frame

        try:
            enhanced = frame.copy()
            height, width = enhanced.shape[:2]

            # --- Vectorized interlacing-artifact detection (was a Python loop) ---
            rows_to_check = min(height, 100)
            if rows_to_check > 1:
                block = enhanced[:rows_to_check].astype(np.int32)
                row_diffs = np.abs(block[1:] - block[:-1]).sum(axis=(1, 2)) / width

                avg_diff = row_diffs.mean()
                variance = ((row_diffs - avg_diff) ** 2).mean()

                # If variance is high, it suggests interlacing or partial frame capture
                if variance > 10000:  # Threshold determined empirically
                    logger.debug("Detected possible interlacing artifacts, applying deinterlacing")

                    # --- Vectorized deinterlacing blend (was a Python loop) ---
                    f = enhanced.astype(np.float32)
                    deinterlaced = f.copy()
                    deinterlaced[1:-1] = (
                        f[:-2] * 0.25 +
                        f[1:-1] * 0.5 +
                        f[2:] * 0.25
                    )
                    enhanced = deinterlaced.astype(np.uint8)

            # 2. Apply general image enhancements for better quality
            # Adjust brightness and contrast
            alpha = 1.05  # Slight contrast increase (1.0 is no change)
            beta = 3      # Slight brightness increase
            enhanced = cv2.convertScaleAbs(enhanced, alpha=alpha, beta=beta)

            # Apply gentle sharpening if image appears soft
            # Calculate overall image sharpness
            gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

            # If image is softer than threshold, apply sharpening
            if laplacian_var < 100:  # Empirical threshold for softness
                kernel = np.array([[-1, -1, -1],
                                    [-1, 9, -1],
                                    [-1, -1, -1]])
                enhanced = cv2.filter2D(enhanced, -1, kernel)

            return enhanced

        except Exception as e:
            logger.error(f"Error enhancing frame quality: {str(e)}")
            # If enhancement fails, return original frame
            return frame
    
    def start_processing(self):
        """Start continuous frame processing in a separate thread with monitoring"""
        if self.running:
            return
            
        self.running = True

        # NEW: dedicated grabber thread (fix #2) - always keeps the newest
        # frame available, independent of processing speed.
        self.grabber_thread = threading.Thread(target=self._grabber_loop)
        self.grabber_thread.daemon = True
        self.grabber_thread.start()

        self.processing_thread = threading.Thread(target=self._frame_processing_loop)
        self.processing_thread.daemon = True
        self.processing_thread.start()
        
        # Start connection monitoring thread
        self.monitoring_thread = threading.Thread(target=self._connection_monitoring_loop)
        self.monitoring_thread.daemon = True
        self.monitoring_thread.start()
        
        logger.info(f"Started continuous processing for camera {self.camera_data.get('name')}")
    
    def stop_processing(self):
        """Stop continuous frame processing"""
        self.running = False

        if self.grabber_thread:
            self.grabber_thread.join(timeout=2.0)
            self.grabber_thread = None

        if self.processing_thread:
            self.processing_thread.join(timeout=1.0)
            self.processing_thread = None
            
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=1.0)
            self.monitoring_thread = None
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def _connection_monitoring_loop(self):
        """Monitor connection and reconnect if needed"""
        last_check_time = time.time()
        
        while self.running:
            try:
                current_time = time.time()
                
                # Check connection periodically
                if current_time - last_check_time > self.connection_watchdog_interval:
                    is_webcam = self.camera_data.get("rtsp_url") == "webcam"
                    # For webcam, only force-reconnect on a hard failure (cap
                    # gone/closed), not on error-count alone - webcam capture
                    # is more prone to transient read hiccups that shouldn't
                    # trigger a full reconnect.
                    needs_reconnect = (
                        self.cap is None or not self.cap.isOpened()
                        or (not is_webcam and self.consecutive_errors > self.max_consecutive_errors / 2)
                    )
                    if needs_reconnect:
                        logger.warning(f"Connection watchdog detected issues with camera {self.camera_data.get('name')}, reconnecting...")
                        self._connect_to_camera()
                    
                    # Log performance statistics using the watchdog's own counter
                    # (separate from fps_count, which belongs to _frame_processing_loop)
                    fps = self.watchdog_fps_count / (current_time - last_check_time)
                    logger.info(f"Camera {self.camera_data.get('name')} - Current FPS: {fps:.2f}, " +
                              f"Frames: {self.frame_count}, Processed: {self.processed_frame_count}")
                    
                    # Calculate average processing time but don't adjust frame skipping
                    if self.processing_times:
                        avg_time = sum(self.processing_times) / len(self.processing_times)
                        logger.debug(f"Average frame processing time: {avg_time*1000:.2f}ms")
                        
                        # Don't auto-adjust skip_frames to maintain full quality
                    
                    # Reset monitoring counters
                    self.watchdog_fps_count = 0
                    self.processing_times = []
                    last_check_time = current_time
                
                # Sleep to avoid consuming CPU
                time.sleep(1.0)
                    
            except Exception as e:
                logger.error(f"Error in connection monitoring: {str(e)}")
                time.sleep(5.0)
    
    def _frame_processing_loop(self):
        """Process frames continuously at the target FPS rate with better error handling and frame skipping.

        NOTE: _get_frame() no longer performs the actual camera read (that
        now happens continuously in _grabber_loop on its own thread) - it
        just returns a copy of the latest grabbed frame. Frame quality
        enhancement is applied here, right before processing, on whatever
        the newest frame is.
        """
        last_frame_time = time.time()
        self.fps_timer = time.time()
        self.fps_count = 0
        
        while self.running:
            try:
                current_time = time.time()
                elapsed = current_time - last_frame_time
                
                # Calculate FPS every 5 seconds (uses self.fps_count, separate from
                # self.watchdog_fps_count used by _connection_monitoring_loop)
                if current_time - self.fps_timer >= 5.0:
                    if self.fps_count > 0:
                        fps = self.fps_count / (current_time - self.fps_timer)
                        logger.debug(f"Camera {self.camera_data.get('name')} processing at {fps:.2f} FPS")
                    else:
                        logger.info(f"Camera {self.camera_data.get('name')} - no frames processed in the last 5 seconds")
                    
                    self.fps_timer = current_time
                    self.fps_count = 0
                
                # Get and process a new frame at target rate
                if elapsed >= self.frame_interval:
                    frame = self._get_frame()
                    if frame is not None:
                        # Apply frame quality enhancement (moved here from _get_frame,
                        # since _get_frame no longer performs the raw camera read)
                        frame = self._enhance_frame_quality(frame)

                        # Only process every Nth frame
                        if self.frame_count % self.skip_frames == 0:
                            start_time = time.time()
                            
                            # Process the frame with thread safety
                            with self.process_lock:
                                self._process_frame(frame)
                            
                            # Track processing performance
                            processing_time = time.time() - start_time
                            self.processing_times.append(processing_time)
                            if len(self.processing_times) > self.max_processing_times:
                                self.processing_times.pop(0)
                                
                            self.processed_frame_count += 1
                    
                    # Update last frame time based on actual time
                    last_frame_time = time.time()
                else:
                    # Sleep a bit to avoid tight CPU loop
                    time.sleep(max(0, min(0.01, self.frame_interval - elapsed)))
                    
            except Exception as e:
                current_time = time.time()
                # Limit error logging to avoid spamming
                if current_time - self.last_error_time > self.error_threshold:
                    logger.error(f"Error in frame processing loop: {str(e)}")
                    self.last_error_time = current_time
                
                # Don't retry too quickly on errors
                time.sleep(1.0)
    
    def process(self):
        """Process the rule by starting the continuous processing thread"""
        if not self.running:
            self.start_processing()
        return True
    
    def stop(self):
        """Stop the processor"""
        self.stop_processing()
    
    @abstractmethod
    def _process_frame(self, frame):
        """Process a frame based on the rule type"""
        pass
    
    def _save_frame(self, frame, filename):
        """Save a frame to disk with quality optimization"""
        try:
            # Use 90% JPEG quality for good file size vs quality balance
            compression_params = [cv2.IMWRITE_JPEG_QUALITY, 90]
            
            # Use PNG for transparent images or images with alpha channel
            if len(frame.shape) > 2 and frame.shape[2] == 4:  # Has alpha channel
                compression_params = [cv2.IMWRITE_PNG_COMPRESSION, 1]  # Low compression for speed
                cv2.imwrite(filename, frame, compression_params)
            else:
                cv2.imwrite(filename, frame, compression_params)
            return True
        except Exception as e:
            logger.error(f"Error saving frame: {str(e)}")
            return False