import json
import math
import os
from typing import Any, List, Optional
from sqlalchemy import create_engine, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "attendance.db")
FACES_DIR = os.path.join(BASE_DIR, "registered_faces")
SQLALCHEMY_DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def parse_sface_embedding(raw_value: Any, version: str = "sface_v1") -> Optional[List[float]]:
    """Parses and validates a 128-D SFace embedding from JSON text or parsed Python data."""
    if raw_value is None:
        return None

    parsed = raw_value
    if isinstance(raw_value, str):
        try:
            parsed = json.loads(raw_value)
        except Exception:
            return None

    emb = None
    if isinstance(parsed, dict):
        if parsed.get("version") != version:
            return None
        emb = parsed.get("embedding")
    elif isinstance(parsed, list):
        emb = parsed

    if not isinstance(emb, list) or len(emb) != 128:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in emb):
        return None
    return [float(v) for v in emb]


def _is_valid_sface_json(raw_value: str) -> bool:
    """Returns True only if raw_value is a valid 128-D SFace embedding JSON payload."""
    return parse_sface_embedding(raw_value) is not None


def _photo_exists_on_disk(face_image_path: Optional[str]) -> bool:
    if not face_image_path:
        return False
    filename = os.path.basename(face_image_path)
    if not filename:
        return False
    return os.path.isfile(os.path.join(FACES_DIR, filename))


def ensure_schema():
    """Applies SQLite column migrations and clears non-SFace legacy vectors without deleting student accounts or logs."""
    with engine.begin() as conn:
        cols = [row[1] for row in conn.execute(text("PRAGMA table_info(students)")).fetchall()]
        if not cols:
            return
        if "face_image_path" not in cols:
            conn.execute(text("ALTER TABLE students ADD COLUMN face_image_path VARCHAR"))

        rows = conn.execute(text("SELECT id, face_features, face_image_path FROM students")).fetchall()
        for student_id, raw_features, face_image_path in rows:
            has_photo = _photo_exists_on_disk(face_image_path)
            if raw_features is not None and not _is_valid_sface_json(raw_features):
                if has_photo:
                    conn.execute(
                        text("UPDATE students SET face_features = NULL WHERE id = :sid"),
                        {"sid": student_id},
                    )
                else:
                    conn.execute(
                        text("UPDATE students SET face_features = NULL, face_image_path = NULL WHERE id = :sid"),
                        {"sid": student_id},
                    )
            elif face_image_path is not None and not has_photo:
                conn.execute(
                    text("UPDATE students SET face_image_path = NULL WHERE id = :sid"),
                    {"sid": student_id},
                )


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
