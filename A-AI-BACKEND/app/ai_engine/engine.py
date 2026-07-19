import json
import logging
import os
import threading
import time
from datetime import datetime
from typing import Dict, List, Any, Optional
import uuid
import asyncio

from app.core.config import settings
from app.services.camera_service import camera_service
from app.services.user_service import UserService
from app.utils.stream_validator import StreamValidator

# Set up logging
logger = logging.getLogger(__name__)

class AIEngine:
    """
    The main AI Engine class that orchestrates rule processing and camera streams
    """
    def __init__(self):
        self.rules: Dict[str, Any] = {}  # Store rules by ID
        self.cameras: Dict[str, Any] = {}  # Store camera info by ID
        self.users: Dict[str, Any] = {}  # Store user info by ID
        self.active_processors: Dict[str, Any] = {}  # Store active processors by camera ID
        self.running: bool = False
        self.user_service = UserService()  # Create our own instance
        self.attendance_records: Dict[str, Any] = {}  # Format: {date: {user_id: {'entry': time, 'exit': time, 'present': bool}}}
        self.unauthorized_logs: List[Any] = []  # List of unauthorized entry logs
        self.camera_active_status_cache: Dict[str, bool] = {}  # Initialize cache here

        # Create logs directory if it doesn't exist
        self.logs_dir = settings.BASE_DIR / "logs"
        os.makedirs(self.logs_dir, exist_ok=True)
        
        # Create attendance directory if it doesn't exist
        self.attendance_dir = settings.BASE_DIR / "data" / "attendance"
        os.makedirs(self.attendance_dir, exist_ok=True)
        
        # Create unauthorized directory if it doesn't exist
        self.unauthorized_dir = settings.BASE_DIR / "data" / "unauthorized"
        os.makedirs(self.unauthorized_dir, exist_ok=True)
    
        self._load_data()  # Moved _load_data() call to the end of __init__
    
    def _load_data(self):
        """Load rules, cameras, and users data from JSON files"""
        # Load rules
        rules_file = settings.DATA_DIR / "rules.json"
        if os.path.exists(rules_file):
            with open(rules_file, 'r') as f:
                self.rules = json.load(f)
                logger.info(f"Loaded {len(self.rules)} rules from {rules_file}")
        
        # Load cameras
        cameras_file = settings.DATA_DIR / "cameras.json"
        if os.path.exists(cameras_file):
            with open(cameras_file, 'r') as f:
                loaded_cameras = json.load(f)
                # IMPORTANT: replace self.cameras entirely rather than merging.
                # Previously this only ever added/overwrote keys into the
                # existing dict and never removed stale ones, so cameras
                # deleted on disk stayed alive in memory, and (combined with
                # code elsewhere that persisted self.cameras back to disk)
                # could resurrect/clobber concurrent edits. A full replace
                # keeps in-memory state a true mirror of the file.
                self.cameras = dict(loaded_cameras)
                self.camera_active_status_cache = {
                    cam_id: cam_data.get("is_active", False)
                    for cam_id, cam_data in loaded_cameras.items()
                }
                logger.info(f"Loaded {len(self.cameras)} cameras from {cameras_file}")
        else:
            self.cameras = {}
            self.camera_active_status_cache = {}
            logger.info(f"Cameras file not found at {cameras_file}")
        
        # Load users
        users_file = settings.DATA_DIR / "users.json"
        if os.path.exists(users_file):
            with open(users_file, 'r') as f:
                self.users = json.load(f)
                logger.info(f"Loaded {len(self.users)} users from {users_file}")
    
    def start(self):
        """Start the AI engine processing"""
        if self.running:
            logger.info("AI Engine is already running")
            return
        
        self.running = True
        self._load_data()  # Reload data before starting
        
        # Start monitoring thread
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        
        logger.info("AI Engine started successfully")
    
    def stop(self):
        """Stop the AI engine processing"""
        if not self.running:
            logger.info("AI Engine is not running")
            return
        
        self.running = False
        
        # Clean up any active processors
        for camera_id, processor in self.active_processors.items():
            processor.stop()
        
        self.active_processors = {}
        logger.info("AI Engine stopped successfully")
    
    def _monitor_loop(self):
        """Monitor loop to process rules, camera streams, and update active status."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            while self.running:
                # Reload data FIRST so we pick up cameras added/removed via the
                # API before doing the stream-status pass. Previously this
                # reload happened only inside _process_rules(), AFTER the
                # stream check ran on a stale self.cameras snapshot - so a
                # freshly-added camera wouldn't be seen until the next cycle,
                # and status updates for older cameras could be written back
                # using out-of-date info.
                self._load_data()

                # Check and update camera active statuses
                loop.run_until_complete(self._check_camera_streams_async())
    
                self._process_rules()  # This remains synchronous for now
                self._initialize_filter_processors()  # This remains synchronous
                
                time.sleep(settings.AI_ENGINE_MONITOR_INTERVAL_SECONDS)  # Use a configurable interval
        except Exception as e:
            logger.error(f"Error in monitor loop: {str(e)}", exc_info=True)
            self.running = False
        finally:
            loop.close()
    
    async def _check_camera_streams_async(self):
        """Periodically checks all camera streams and updates their active status."""
        logger.debug("Checking camera stream statuses...")
        # Create a temporary copy of camera IDs to iterate over, in case self.cameras is modified elsewhere
        current_camera_ids = list(self.cameras.keys())
        
        for camera_id in current_camera_ids:
            processor_running = any(
                 p.camera_data.get("id") == camera_id and p.running
                for p in self.active_processors.values()
            )
            if processor_running:
                 logger.debug(f"Skipping validation for camera {camera_id}")
                 continue
            camera_data = self.cameras.get(camera_id)
            if not camera_data or not camera_data.get("rtsp_url"):
                logger.debug(f"Camera {camera_id} has no data or RTSP URL, skipping status check.")
                continue

            rtsp_url = camera_data["rtsp_url"]
            is_currently_active = False  # Assume inactive until proven active
            try:
                validation_result = await asyncio.to_thread(StreamValidator.validate_rtsp_stream, rtsp_url)
                is_currently_active = validation_result.get("is_valid", False)
                logger.debug(f"Camera {camera_id} ({rtsp_url}) validation: {validation_result}")

            except Exception as e:
                logger.error(f"Error validating stream for camera {camera_id} ({rtsp_url}): {e}")
                is_currently_active = False

            # Update status if it has changed from the cached status
            previous_status = self.camera_active_status_cache.get(camera_id, False)
            if is_currently_active != previous_status:
                logger.info(f"Camera {camera_id} status changed: {previous_status} -> {is_currently_active}")
                # camera_service.update_camera_active_status now does its own
                # locked read-modify-write against the file, so this is safe
                # even if a camera was added/deleted concurrently via the API.
                updated_camera = await camera_service.update_camera_active_status(camera_id, is_currently_active)
                if updated_camera:
                    self.camera_active_status_cache[camera_id] = updated_camera.is_active
                    # Update self.cameras entry as well to keep it in sync with the persisted data
                    if camera_id in self.cameras:
                        self.cameras[camera_id]["is_active"] = updated_camera.is_active
                else:
                    logger.warning(f"Failed to update active status for camera {camera_id} in service.")
            else:
                logger.debug(f"Camera {camera_id} status unchanged ({is_currently_active}).")
    
    def _initialize_filter_processors(self):
        """Initialize processors for cameras with specific filters enabled (without rules)"""
        try:
            # Initialize any filter processors here if needed
            pass
        except Exception as e:
            logger.error(f"Error initializing filter processors: {str(e)}")
    
    def _process_rules(self):
        """Process all enabled rules"""
        try:
            # Rules may have changed; reload just the rules/users portion.
            # Cameras were already refreshed at the top of _monitor_loop for
            # this cycle, so no need to reload them again here.
            self._load_data()
            
            # Process each rule
            for rule_id, rule_data in self.rules.items():
                if not rule_data.get("enabled", False):
                    continue
                
                camera_id = rule_data.get("cameraId")
                event_type = rule_data.get("event")
                
                # Skip if no camera ID or camera doesn't exist
                if not camera_id or camera_id not in self.cameras:
                    continue
                
                camera = self.cameras[camera_id]
                
                # Check if camera's filters have the required filter enabled
                filters_enabled = False
                for filter_config in camera.get("filters", []):
                    if filter_config.get("filter_name", "").lower() == event_type.lower() and filter_config.get("enabled", False):
                        filters_enabled = True
                        break
                
                if not filters_enabled:
                    logger.info(f"Camera {camera_id} does not have the {event_type} filter enabled, skipping rule {rule_id}")
                    continue
                
                # Process based on rule type
                if event_type == "attendance":
                    from .processors.attendance_processor import AttendanceProcessor
                    
                    # Get or create attendance processor for this rule
                    if rule_id not in self.active_processors:
                        self.active_processors[rule_id] = AttendanceProcessor(
                            rule_data, 
                            camera, 
                            self.users,
                            self.attendance_dir
                        )
                    else:
                        # BUG FIX: once a processor was created for a rule, it
                        # kept the users_data dict it was handed at
                        # construction time forever - never touched again.
                        # _load_data() above refreshes self.users every
                        # cycle (a newly-registered user DOES show up in
                        # self.users here), but that fresh data never
                        # reached the already-running processor's internal
                        # state. Net effect: a user registered after the
                        # engine/processor started was invisible to
                        # attendance scanning until a full backend restart.
                        # Reassigning users_data each cycle keeps the running
                        # processor in sync with disk without recreating it
                        # (recreating would also wipe its in-memory
                        # attendance_records/face_embeddings_cache).
                        self.active_processors[rule_id].users_data = self.users
                    
                    # Process the rule
                    self.active_processors[rule_id].process()
                
                elif event_type == "authorized_entry":
                    from .processors.authorized_entry_processor import AuthorizedEntryProcessor
                    
                    # Get or create authorized entry processor for this rule
                    if rule_id not in self.active_processors:
                        self.active_processors[rule_id] = AuthorizedEntryProcessor(
                            rule_data, 
                            camera, 
                            self.users,
                            self.unauthorized_dir
                        )
                    else:
                        # Same fix as the attendance processor above - keep
                        # this already-running processor's user list synced
                        # with newly registered users each cycle.
                        self.active_processors[rule_id].users_data = self.users
                    
                    # Process the rule
                    self.active_processors[rule_id].process()
                
                elif event_type.lower() == "ollamavision":
                    from .processors.ai_vision_processor import OllamaVisionProcessor
                    
                    # Get or create Ollama Vision processor for this rule
                    if rule_id not in self.active_processors:
                        self.active_processors[rule_id] = OllamaVisionProcessor(
                            rule_data,
                            camera,
                            self.users,
                            self.unauthorized_dir
                        )
                    
                    # Process the rule
                    self.active_processors[rule_id].process()
        
        except Exception as e:
            logger.error(f"Error processing rules: {str(e)}")
    
    def get_attendance_records(self, date=None):
        """Get attendance records for a specific date or all dates"""
        if not date:
            return self.attendance_records
        
        return self.attendance_records.get(date, {})
    
    def get_unauthorized_logs(self, date=None):
        """Get unauthorized entry logs for a specific date or all dates"""
        if not date:
            return self.unauthorized_logs
        
        # Filter logs for the specified date
        date_logs = [log for log in self.unauthorized_logs if log.get("date") == date]
        return date_logs