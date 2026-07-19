import cv2
import json
import logging
import os
import time
import threading
from datetime import datetime
from typing import Dict, Any
import numpy as np

from groq import Groq

from app.core.config import settings
from .base_processor import BaseProcessor
from app.ai_engine.models.yolo_model import YOLOModel

logger = logging.getLogger(__name__)


class OllamaVisionProcessor(BaseProcessor):
    """
    YOLO + Groq Vision Processor
    """

    def __init__(self, camera_data: Dict, users_data: Dict, output_dir: str):

        super().__init__({}, camera_data, users_data, output_dir)

        # ----------------------------
        # Groq Configuration
        # ----------------------------

        self.model = "llama-3.3-70b-versatile"

        self.api_key = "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"

        self.client = Groq(
            api_key=self.api_key
        )

        logger.info(
            f"Loaded Groq Model : {self.model}"
        )

        # ----------------------------
        # YOLO Model
        # ----------------------------

        self.yolo = YOLOModel()

        logger.info(
            "YOLO Model Loaded Successfully"
        )

        # ----------------------------
        # Prompt Loader
        # ----------------------------

        self.prompts = self._load_prompts()

        # ----------------------------
        # Query Settings
        # ----------------------------

        self.query_lock = threading.Lock()

        self.last_query_time = 0

        self.query_cooldown = 1

        self.query_timeout = 30

        # ----------------------------
        # Output Folder
        # ----------------------------

        self.query_output_dir = os.path.join(
            output_dir,
            "queries"
        )

        os.makedirs(
            self.query_output_dir,
            exist_ok=True
        )

        # ----------------------------
        # Runtime Variables
        # ----------------------------

        self.is_active = False

        self.last_frame = None

        self.last_process_time = time.time()

        logger.info(
    f"Vision Processor Ready : {self.camera_data.get('name')}"
)
    
    def _load_prompts(self):
        """
        Default prompts used for Groq.
        """

        return {
            "system": (
                "You are an Airport Surveillance AI."
                " Answer ONLY using the provided detection summary."
                " Never guess."
                " If something is not detected, clearly say it is not detected."
            )
        }


    def process(self):
        """
        Start Camera Processor
        """

        if self.running:
            return

        self.running = True

        self.last_process_time = time.time()

        if not self._connect_to_camera():

            logger.error(
                f"Unable to connect camera : {self.camera_data.get('name')}"
            )

            self.running = False

            return

        self.processing_thread = threading.Thread(
            target=self._processing_loop,
            daemon=True
        )

        self.processing_thread.start()

        self.monitoring_thread = threading.Thread(
            target=self._monitor_connection,
            daemon=True
        )

        self.monitoring_thread.start()

        self.is_active = True

        logger.info(
            f"Processor Started : {self.camera_data.get('name')}"
        )


    def _processing_loop(self):

        while self.running:

            try:

                frame = self._get_frame()

                if frame is None:

                    time.sleep(0.02)

                    continue

                self.last_frame = frame

                self.last_process_time = time.time()

                time.sleep(self.frame_interval)

            except Exception as e:

                logger.error(
                    f"Processing Error : {e}"
                )

                time.sleep(1)


    def _monitor_connection(self):

        time.sleep(10)

        while self.running:

            try:

                current_time = time.time()

                if (
                    current_time - self.last_process_time
                    > self.connection_watchdog_interval
                ):

                    logger.warning(
                        "Camera timeout. Reconnecting..."
                    )

                    if self.cap is not None:

                        self.cap.release()

                        self.cap = None

                    time.sleep(1)

                    if self._connect_to_camera():

                        logger.info(
                            "Camera Reconnected Successfully"
                        )

                        self.last_process_time = time.time()

                    else:

                        logger.error(
                            "Failed To Reconnect Camera"
                        )

                time.sleep(5)

            except Exception as e:

                logger.error(
                    f"Monitor Error : {e}"
                )

                time.sleep(5)
                
    def process_query(self, query: str) -> Dict:
        """
        Answer a user query using YOLO detections + Groq.
        """

        if not self.is_active:
            return {
                "success": False,
                "error": "Vision processor is not active."
            }

        with self.query_lock:

            current_time = time.time()

            if current_time - self.last_query_time < self.query_cooldown:
                time.sleep(self.query_cooldown)

            self.last_query_time = time.time()

            try:

                frame = self.last_frame

                if frame is None:
                    return {
                        "success": False,
                        "error": "No frame available."
                    }

                # -----------------------
                # YOLO Detection
                # -----------------------

                persons = self.yolo.detect_persons(frame)

                person_count = len(persons)

                vehicle_count = 0
                gunny_bag_count = 0

                unauthorized = False

                # -----------------------
                # Detection Summary
                # -----------------------

                summary = f"""
Camera Detection Summary

People Detected : {person_count}

Vehicles Detected : {vehicle_count}

Gunny Bags Detected : {gunny_bag_count}

Unauthorized Person : {unauthorized}
"""

                system_prompt = self.prompts["system"]

                final_prompt = f"""
{system_prompt}

{summary}

User Question:

{query}

Answer only using the detection summary.

Do not guess.
"""

                # -----------------------
                # Groq API
                # -----------------------

                response = self.client.chat.completions.create(

                    model=self.model,

                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": final_prompt
                        }
                    ],

                    temperature=0.2,

                    max_tokens=250

                )

                answer = response.choices[0].message.content

                self._save_query_result(
                    query,
                    answer,
                    frame
                )

                return {
                    "success": True,
                    "response": answer,
                    "camera_id": self.camera_data.get("id"),
                    "camera_name": self.camera_data.get("name"),
                    "timestamp": datetime.now().isoformat(),
                    "model": self.model
                }

            except Exception as e:

                logger.error(
                    f"Groq Error : {e}"
                )

                return {
                    "success": False,
                    "error": str(e)
                }
                
    def process_uploaded_frame(self, frame, query: str):
        """
         Process uploaded image/video frame using YOLO + Groq
        """

        try:

            if frame is None:
                return {
                    "success": False,
                    "error": "No frame received."
                }

            # -----------------------------
            # YOLO Detection
            # -----------------------------

            persons = self.yolo.detect_persons(frame)

            person_count = len(persons)

            vehicle_count = 0
            gunny_bag_count = 0
            unauthorized = False

            summary = f"""
Camera Detection Summary

People Detected : {person_count}

Vehicles Detected : {vehicle_count}

Gunny Bags Detected : {gunny_bag_count}

Unauthorized Person : {unauthorized}
"""

            system_prompt = self.prompts["system"]

            prompt = f"""
{system_prompt}

{summary}

User Question:

{query}

Answer ONLY using the detection summary.
Do not guess.
"""

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.2,
                max_tokens=250
            )

            answer = response.choices[0].message.content

            self._save_query_result(
                query,
                answer,
                frame
            )

            return {
                "success": True,
                "response": answer,
                "timestamp": datetime.now().isoformat(),
                "model": self.model
            }

        except Exception as e:

            logger.error(
                f"Uploaded Frame Error: {e}"
            )

            return {
                "success": False,
                "error": str(e)
            }   
                    
    def _process_frame(self, frame):
        """
        Store latest frame.

        Detection happens only when
        user asks a question.
        """

        self.last_frame = frame

        return None


    def stop(self):
        """
        Stop Vision Processor
        """

        logger.info(
            "Stopping Vision Processor..."
        )

        self.running = False

        self.is_active = False

        try:

            if self.cap is not None:

                self.cap.release()

                self.cap = None

        except Exception as e:

            logger.error(
                f"Camera Release Error : {e}"
            )

        try:

            if hasattr(self, "processing_thread"):

                if self.processing_thread.is_alive():

                    self.processing_thread.join(
                        timeout=2
                    )

        except Exception:

            pass

        try:

            if hasattr(self, "monitoring_thread"):

                if self.monitoring_thread.is_alive():

                    self.monitoring_thread.join(
                        timeout=2
                    )

        except Exception:

            pass

        logger.info(
            "Vision Processor Stopped"
        )


    def _save_query_result(
        self,
        query,
        response,
        frame
    ):
        """
        Save query, answer and frame.
        """

        try:

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            filename = (
                f"{timestamp}_"
                f"{self.camera_data.get('id')}"
            )

            image_path = os.path.join(

                self.query_output_dir,

                filename + ".jpg"

            )

            cv2.imwrite(
                image_path,
                frame
            )

            metadata = {

                "query": query,

                "response": response,

                "camera_id":
                    self.camera_data.get("id"),

                "camera_name":
                    self.camera_data.get("name"),

                "timestamp":
                    datetime.now().isoformat(),

                "model":
                    self.model,

                "image":
                    image_path

            }

            json_path = os.path.join(

                self.query_output_dir,

                filename + ".json"

            )

            with open(
                json_path,
                "w"
            ) as file:

                json.dump(

                    metadata,

                    file,

                    indent=4

                )

            logger.info(
                "Query Saved Successfully"
            )

        except Exception as e:

            logger.error(
                f"Save Error : {e}"
            )
        
