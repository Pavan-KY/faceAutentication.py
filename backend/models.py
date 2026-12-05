import datetime
from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from database import Base

class Admin(Base):
    __tablename__ = "admins"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class Student(Base):
    __tablename__ = "students"

    id = Column(Integer, primary_key=True, index=True)
    roll_number = Column(String, unique=True, index=True, nullable=False)
    name = Column(String, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    # JSON string containing the SFace embedding payload used for validation
    face_features = Column(Text, nullable=True)
    # Permanent filesystem path (relative to backend/registered_faces) of the student's registered photo
    face_image_path = Column(String, nullable=True)
    registered_at = Column(DateTime, default=datetime.datetime.utcnow)

    attendance_logs = relationship("AttendanceLog", back_populates="student", cascade="all, delete-orphan")

class AttendanceLog(Base):
    __tablename__ = "attendance_logs"

    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(Integer, ForeignKey("students.id"), nullable=False)
    status = Column(String, default="Present", nullable=False) # e.g. Present, Late
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    device_info = Column(String, nullable=True)

    student = relationship("Student", back_populates="attendance_logs")
