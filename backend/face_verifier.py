import json
import cv2
import numpy as np
import os
import threading
import urllib.request
from typing import Any, List, Optional, Tuple
from database import parse_sface_embedding


class FaceVerifier:
    SFACE_VERSION = "sface_v1"
    # Official OpenCV SFace cosine threshold is 0.363; 0.40 is stricter against impostors
    DEFAULT_COSINE_THRESHOLD = 0.40

    def __init__(self):
        self.model_dir = os.path.dirname(os.path.abspath(__file__))
        self.detector_model_path = os.path.join(self.model_dir, "face_detection_yunet_2023mar.onnx")
        self.recognizer_model_path = os.path.join(self.model_dir, "face_recognition_sface_2021dec.onnx")

        self._ensure_model(
            self.detector_model_path,
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        )
        self._ensure_model(
            self.recognizer_model_path,
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        )

        self._lock = threading.Lock()
        self.detector = cv2.FaceDetectorYN.create(
            self.detector_model_path,
            "",
            (320, 320),
            0.75,
            0.3,
            5000,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(self.recognizer_model_path, "")

    def _ensure_model(self, model_path: str, model_url: str):
        """Downloads an ONNX model bundle if not already present."""
        if not os.path.exists(model_path):
            print(f"Model file {os.path.basename(model_path)} not found. Downloading...")
            try:
                req = urllib.request.Request(model_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as resp, open(model_path, "wb") as out:
                    out.write(resp.read())
                print(f"Downloaded {os.path.basename(model_path)} successfully!")
            except Exception as e:
                raise RuntimeError(
                    f"Could not download {os.path.basename(model_path)}: {e}. "
                    f"Please place it manually inside {self.model_dir}"
                )

    def extract_face_result(self, image_bytes: bytes) -> Tuple[str, Optional[List[float]]]:
        """
        Detects a single face with YuNet and extracts a 128-D SFace identity embedding.
        Returns (status, embedding) where status is 'ok', 'invalid_image', 'no_face', or 'multiple_faces'.
        """
        if not image_bytes:
            return "invalid_image", None

        nparr = np.frombuffer(image_bytes, np.uint8)
        if nparr.size == 0:
            return "invalid_image", None
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return "invalid_image", None

        h, w = img.shape[:2]
        if w < 40 or h < 40:
            return "no_face", None

        try:
            with self._lock:
                self.detector.setInputSize((w, h))
                _, faces = self.detector.detect(img)
                if faces is None or len(faces) == 0:
                    return "no_face", None
                # Filter out tiny false-positive detections
                valid_faces = [f for f in faces if f[2] >= 40 and f[3] >= 40]
                if len(valid_faces) == 0:
                    return "no_face", None
                if len(valid_faces) > 1:
                    return "multiple_faces", None

                aligned_face = self.recognizer.alignCrop(img, valid_faces[0])
                feature = self.recognizer.feature(aligned_face)
        except Exception:
            return "no_face", None

        embedding = feature.flatten().astype(float).tolist()
        return "ok", embedding

    def extract_face_vector(self, image_bytes: bytes) -> Optional[List[float]]:
        """Backwards-compatible wrapper returning only the 128-D SFace embedding or None."""
        status, embedding = self.extract_face_result(image_bytes)
        return embedding if status == "ok" else None

    @staticmethod
    def normalize_image_to_jpeg(image_bytes: bytes) -> Optional[bytes]:
        """Validates image bytes and re-encodes them as a clean JPEG byte buffer."""
        if not image_bytes:
            return None
        nparr = np.frombuffer(image_bytes, np.uint8)
        if nparr.size == 0:
            return None
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return None
        ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            return None
        return encoded.tobytes()

    @classmethod
    def parse_stored_embedding(cls, stored_data: Any) -> Optional[List[float]]:
        """Extracts an SFace 128-D embedding from stored DB JSON, returning None for invalid or missing profiles."""
        return parse_sface_embedding(stored_data, version=cls.SFACE_VERSION)

    @classmethod
    def serialize_embedding(cls, embedding: List[float]) -> str:
        """Serializes a 128-D SFace embedding with its schema version."""
        return json.dumps({"version": cls.SFACE_VERSION, "embedding": embedding})

    def verify_faces(
        self,
        vector1: List[float],
        vector2: List[float],
        threshold: float = DEFAULT_COSINE_THRESHOLD,
    ) -> Tuple[bool, float]:
        """Compares two 128-D SFace embeddings using cosine similarity."""
        if not vector1 or not vector2 or len(vector1) != 128 or len(vector2) != 128:
            return False, 0.0

        f1 = np.array(vector1, dtype=np.float32).reshape(1, -1)
        f2 = np.array(vector2, dtype=np.float32).reshape(1, -1)

        with self._lock:
            cosine_score = float(self.recognizer.match(f1, f2, cv2.FaceRecognizerSF_FR_COSINE))

        is_match = cosine_score >= threshold
        confidence = max(0.0, min(100.0, cosine_score * 100.0))
        return bool(is_match), float(confidence)


# Singleton instance
verifier = FaceVerifier()
