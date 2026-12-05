import datetime
import json
import os
import re
from typing import Optional, List
from fastapi import FastAPI, Depends, HTTPException, Request, status, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
import uvicorn

import models
from database import get_db, engine, Base, ensure_schema, SessionLocal, FACES_DIR
import auth
from face_verifier import verifier

# Create DB tables and apply lightweight column migrations
Base.metadata.create_all(bind=engine)
ensure_schema()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(os.path.dirname(BASE_DIR), "frontend")
os.makedirs(FACES_DIR, exist_ok=True)

app = FastAPI(title="Face-Auth Attendance Portal API", version="1.0.0")

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": f"Internal server error: {str(exc)}"}
    )

# Helper to format datetime
def format_datetime(dt: datetime.datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def get_student_photo_abs_path(student: models.Student) -> Optional[str]:
    """Resolves the student's permanent photo path inside FACES_DIR if it exists on disk."""
    if not student.face_image_path:
        return None
    filename = os.path.basename(student.face_image_path)
    abs_path = os.path.join(FACES_DIR, filename)
    return abs_path if os.path.isfile(abs_path) else None


def save_permanent_student_photo(
    student_id: int,
    roll_number: str,
    image_bytes: bytes,
    replace_existing: bool = False,
) -> str:
    """Saves the validated registration photo permanently on disk tied to the student's database ID."""
    jpeg_bytes = verifier.normalize_image_to_jpeg(image_bytes)
    if jpeg_bytes is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid image data. Please capture a valid face photo."
        )
    safe_roll = re.sub(r"[^A-Za-z0-9_-]", "_", roll_number).strip("_") or "student"
    filename = f"student_{student_id}_{safe_roll}.jpg"
    abs_path = os.path.join(FACES_DIR, filename)
    if os.path.exists(abs_path) and not replace_existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A permanent photo already exists for this student account."
        )
    with open(abs_path, "wb") as f:
        f.write(jpeg_bytes)
    return filename


def extract_single_face_or_raise(image_bytes: bytes, context: str) -> List[float]:
    """Extracts a single 128-D SFace embedding or raises an informative 422 HTTP error."""
    face_status, embedding = verifier.extract_face_result(image_bytes)
    if face_status == "invalid_image":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid {context} image. Please capture a clear photo from the camera."
        )
    if face_status == "multiple_faces":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Multiple faces detected. Only one person may appear in front of the camera."
        )
    if face_status != "ok" or embedding is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No clear face detected. Please align your face directly in front of the camera."
        )
    return embedding


def resolve_student_sface_embedding(
    student: models.Student,
    db: Optional[Session] = None,
) -> Optional[List[float]]:
    """
    Returns the student's 128-D SFace embedding if available, or backfills it from their
    permanent face photo on disk if present. Returns None if no valid face profile exists.
    """
    if student.face_features:
        embedding = verifier.parse_stored_embedding(student.face_features)
        if embedding is not None:
            return embedding

    photo_path = get_student_photo_abs_path(student)
    if photo_path:
        try:
            with open(photo_path, "rb") as f:
                photo_bytes = f.read()
            face_status, embedding = verifier.extract_face_result(photo_bytes)
            if face_status == "ok" and embedding is not None:
                student.face_features = verifier.serialize_embedding(embedding)
                if db is not None:
                    db.commit()
                return embedding
        except Exception:
            pass
    return None


def has_valid_face_profile(student: models.Student, db: Optional[Session] = None) -> bool:
    """Returns True if the student has a valid 128-D SFace embedding or recoverable permanent photo."""
    return resolve_student_sface_embedding(student, db) is not None


def _backfill_missing_embeddings():
    """On startup, ensures any student with a stored permanent photo also has a valid SFace embedding."""
    db = SessionLocal()
    try:
        candidates = db.query(models.Student).filter(
            models.Student.face_features.is_(None),
            models.Student.face_image_path.isnot(None),
        ).all()
        for student in candidates:
            resolve_student_sface_embedding(student, db)
    finally:
        db.close()


_backfill_missing_embeddings()

# --- AUTH ENDPOINTS ---

@app.post("/api/auth/register-admin")
def register_admin(
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db)
):
    # Validations
    if len(password) < 6:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password must be at least 6 characters long"
        )
    if "@" not in email or "." not in email:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid email address format"
        )
    if len(username) < 3:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username must be at least 3 characters long"
        )

    clean_username = username.strip()
    clean_email = email.strip()

    # Check if admin already exists
    existing_admin = db.query(models.Admin).filter(
        (func.lower(models.Admin.email) == clean_email.lower()) | (func.lower(models.Admin.username) == clean_username.lower())
    ).first()
    if existing_admin:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Admin with this email or username already exists"
        )
    
    new_admin = models.Admin(
        username=clean_username,
        email=clean_email,
        password_hash=auth.get_password_hash(password)
    )
    db.add(new_admin)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Admin with this email or username already exists"
        )
    db.refresh(new_admin)
    return {"message": "Admin registered successfully", "admin_id": new_admin.id}

@app.post("/api/auth/login-admin")
def login_admin(
    username_or_email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db)
):
    admin = db.query(models.Admin).filter(
        (models.Admin.email == username_or_email) | (models.Admin.username == username_or_email)
    ).first()
    
    if not admin or not auth.verify_password(password, admin.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials"
        )
        
    token = auth.create_access_token(data={"sub": str(admin.id), "role": "admin"})
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": admin.id,
            "username": admin.username,
            "email": admin.email,
            "role": "admin"
        }
    }

@app.post("/api/auth/register-student")
async def register_student(
    roll_number: str = Form(...),
    name: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    face_image: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    clean_roll = roll_number.strip()
    clean_name = name.strip()
    clean_email = email.strip()

    # Validations
    if len(password) < 6:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password must be at least 6 characters long"
        )
    if "@" not in clean_email or "." not in clean_email:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid email address format"
        )
    if len(clean_roll) < 3:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Roll number must be at least 3 characters long"
        )
    if len(clean_name) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Name must be at least 2 characters long"
        )

    # Check if student exists; allow face re-registration only for an existing student lacking a valid face profile
    matches = db.query(models.Student).filter(
        (func.lower(models.Student.email) == clean_email.lower()) | (func.lower(models.Student.roll_number) == clean_roll.lower())
    ).all()
    if len(matches) > 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email and roll number belong to different existing student accounts."
        )

    image_bytes = await face_image.read()

    if len(matches) == 1:
        existing_student = matches[0]
        if existing_student.email.lower() != clean_email.lower() or existing_student.roll_number.lower() != clean_roll.lower():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Student with this email or roll number already exists."
            )
        if has_valid_face_profile(existing_student, db):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Student with this email or roll number already exists and already has a registered face profile."
            )
        if not auth.verify_password(password, existing_student.password_hash):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="This student account exists without a face profile. Enter your existing account password to register your face."
            )

        face_vector = extract_single_face_or_raise(image_bytes, "registration")
        old_photo_path = get_student_photo_abs_path(existing_student)
        saved_filename = save_permanent_student_photo(
            existing_student.id,
            existing_student.roll_number,
            image_bytes,
            replace_existing=True,
        )
        saved_abs_path = os.path.join(FACES_DIR, saved_filename)
        existing_student.face_features = verifier.serialize_embedding(face_vector)
        existing_student.face_image_path = saved_filename
        try:
            db.commit()
        except Exception:
            db.rollback()
            if os.path.isfile(saved_abs_path) and saved_abs_path != old_photo_path:
                os.remove(saved_abs_path)
            raise
        if old_photo_path and old_photo_path != saved_abs_path and os.path.isfile(old_photo_path):
            os.remove(old_photo_path)
        db.refresh(existing_student)
        return {
            "message": "Face profile registered successfully for your existing account. You can now log in.",
            "student_id": existing_student.id,
            "roll_number": existing_student.roll_number,
            "email": existing_student.email,
            "re_registered": True,
        }

    # New student registration: validate face, reserve student ID via flush, save permanent photo & embedding
    face_vector = extract_single_face_or_raise(image_bytes, "registration")
    new_student = models.Student(
        roll_number=clean_roll,
        name=clean_name,
        email=clean_email,
        password_hash=auth.get_password_hash(password),
        face_features=verifier.serialize_embedding(face_vector),
    )
    db.add(new_student)
    saved_abs_path = None
    try:
        db.flush()
        saved_filename = save_permanent_student_photo(
            new_student.id,
            clean_roll,
            image_bytes,
            replace_existing=False,
        )
        saved_abs_path = os.path.join(FACES_DIR, saved_filename)
        new_student.face_image_path = saved_filename
        db.commit()
    except IntegrityError:
        db.rollback()
        if saved_abs_path and os.path.isfile(saved_abs_path):
            os.remove(saved_abs_path)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Student with this email or roll number already exists"
        )
    except Exception:
        db.rollback()
        if saved_abs_path and os.path.isfile(saved_abs_path):
            os.remove(saved_abs_path)
        raise
    db.refresh(new_student)

    return {
        "message": "Student registered successfully with permanent facial photo",
        "student_id": new_student.id,
        "roll_number": new_student.roll_number,
        "email": new_student.email,
        "re_registered": False,
    }


@app.post("/api/auth/register-face")
async def register_missing_face(
    face_image: UploadFile = File(...),
    setup_token: Optional[str] = Form(None),
    identity: Optional[str] = Form(None),
    password: Optional[str] = Form(None),
    db: Session = Depends(get_db)
):
    """Registers a permanent face photo and SFace embedding for an existing student lacking a valid face profile."""
    student = None
    if setup_token:
        student_id = auth.verify_face_setup_token(setup_token)
        student = db.query(models.Student).filter(models.Student.id == student_id).first()
        if not student:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Student account not found")
    elif identity and password:
        clean_identity = identity.strip().lower()
        student = db.query(models.Student).filter(
            (func.lower(models.Student.email) == clean_identity) | (func.lower(models.Student.roll_number) == clean_identity)
        ).first()
        if not student or not auth.verify_password(password, student.password_hash):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email/roll number or password"
            )
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please verify your email/roll number and password to register your face."
        )

    if has_valid_face_profile(student, db):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This student account already has a registered face profile."
        )

    image_bytes = await face_image.read()
    face_vector = extract_single_face_or_raise(image_bytes, "face registration")
    old_photo_path = get_student_photo_abs_path(student)
    saved_filename = save_permanent_student_photo(
        student.id,
        student.roll_number,
        image_bytes,
        replace_existing=True,
    )
    saved_abs_path = os.path.join(FACES_DIR, saved_filename)
    student.face_features = verifier.serialize_embedding(face_vector)
    student.face_image_path = saved_filename
    try:
        db.commit()
    except Exception:
        db.rollback()
        if os.path.isfile(saved_abs_path) and saved_abs_path != old_photo_path:
            os.remove(saved_abs_path)
        raise
    if old_photo_path and old_photo_path != saved_abs_path and os.path.isfile(old_photo_path):
        os.remove(old_photo_path)
    db.refresh(student)

    return {
        "message": "Face profile registered successfully! You can now log in with face verification.",
        "student_id": student.id,
        "roll_number": student.roll_number,
        "email": student.email,
        "has_photo": True,
        "face_registered": True,
    }


@app.post("/api/auth/login-student")
async def login_student(
    identity: str = Form(...),
    password: str = Form(...),
    face_image: Optional[UploadFile] = File(None),
    db: Session = Depends(get_db)
):
    clean_identity = identity.strip().lower()
    student = db.query(models.Student).filter(
        (func.lower(models.Student.email) == clean_identity) | (func.lower(models.Student.roll_number) == clean_identity)
    ).first()

    if not student or not auth.verify_password(password, student.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email/roll number or password"
        )

    # Check if this student has a registered SFace profile before verifying live capture
    registered_vector = resolve_student_sface_embedding(student, db)
    if registered_vector is None:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={
                "detail": "Face profile is not registered for this student account. Please register your face photo to continue.",
                "code": "FACE_NOT_REGISTERED",
                "setup_token": auth.create_face_setup_token(student.id),
                "student": {
                    "id": student.id,
                    "name": student.name,
                    "roll_number": student.roll_number,
                    "email": student.email,
                },
            },
        )

    if face_image is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Please capture a live face photo to verify your identity."
        )

    image_bytes = await face_image.read()
    live_vector = extract_single_face_or_raise(image_bytes, "login")
    is_match, similarity = verifier.verify_faces(live_vector, registered_vector)
    if not is_match:
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={
                "detail": f"Face verification failed for {student.roll_number}. Captured face does not match the registered face ({round(similarity, 1)}%).",
                "code": "FACE_MISMATCH",
                "similarity": round(similarity, 1),
            },
        )

    token = auth.create_access_token(data={"sub": str(student.id), "role": "student"})
    return {
        "access_token": token,
        "token_type": "bearer",
        "similarity": round(similarity, 1),
        "user": {
            "id": student.id,
            "name": student.name,
            "roll_number": student.roll_number,
            "email": student.email,
            "role": "student",
            "has_photo": get_student_photo_abs_path(student) is not None,
            "face_registered": True,
        }
    }

@app.post("/api/auth/forgot-password-student")
def forgot_password_student(
    email: str = Form(...),
    roll_number: str = Form(...),
    new_password: str = Form(...),
    db: Session = Depends(get_db)
):
    if len(new_password) < 6:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password must be at least 6 characters long"
        )
    student = db.query(models.Student).filter(
        func.lower(models.Student.email) == email.strip().lower(),
        func.lower(models.Student.roll_number) == roll_number.strip().lower()
    ).first()
    if not student:
        raise HTTPException(
            status_code=status.HTTP_444_NOT_FOUND if hasattr(status, 'HTTP_444_NOT_FOUND') else 404,
            detail="Student not found with matching email and roll number"
        )
    student.password_hash = auth.get_password_hash(new_password)
    db.commit()
    return {"message": "Student password updated successfully"}

@app.post("/api/auth/forgot-password-admin")
def forgot_password_admin(
    email: str = Form(...),
    username: str = Form(...),
    new_password: str = Form(...),
    db: Session = Depends(get_db)
):
    admin = db.query(models.Admin).filter(
        models.Admin.email == email,
        models.Admin.username == username
    ).first()
    if not admin:
        raise HTTPException(
            status_code=status.HTTP_444_NOT_FOUND if hasattr(status, 'HTTP_444_NOT_FOUND') else 404,
            detail="Admin not found with matching email and username"
        )
    admin.password_hash = auth.get_password_hash(new_password)
    db.commit()
    return {"message": "Admin password updated successfully"}

# --- STUDENT PORTAL ENDPOINTS ---

@app.get("/api/student/dashboard")
def get_student_dashboard(
    student: models.Student = Depends(auth.get_current_student),
    db: Session = Depends(get_db)
):
    logs = db.query(models.AttendanceLog).filter(
        models.AttendanceLog.student_id == student.id
    ).order_by(models.AttendanceLog.timestamp.desc()).all()
    
    total_days = len(logs)
    present_days = sum(1 for log in logs if log.status == "Present")
    late_days = sum(1 for log in logs if log.status == "Late")
    attendance_rate = (present_days + late_days) / total_days * 100 if total_days > 0 else 0.0

    return {
        "student": {
            "id": student.id,
            "name": student.name,
            "roll_number": student.roll_number,
            "email": student.email,
            "registered_at": format_datetime(student.registered_at),
            "has_photo": get_student_photo_abs_path(student) is not None,
            "face_registered": has_valid_face_profile(student, db),
        },
        "stats": {
            "total_records": total_days,
            "present_count": present_days,
            "late_count": late_days,
            "attendance_rate": round(attendance_rate, 1)
        },
        "logs": [
            {
                "id": log.id,
                "status": log.status,
                "timestamp": format_datetime(log.timestamp),
                "device_info": log.device_info
            }
            for log in logs
        ]
    }

@app.get("/api/student/photo")
def get_student_photo(student: models.Student = Depends(auth.get_current_student)):
    abs_path = get_student_photo_abs_path(student)
    if not abs_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Registered photo not found")
    return FileResponse(abs_path, media_type="image/jpeg")


# --- ATTENDANCE MARKING PORTAL ---

@app.post("/api/attendance/mark-self")
async def mark_attendance_self(
    face_image: UploadFile = File(...),
    device_info: Optional[str] = Form(None),
    student: models.Student = Depends(auth.get_current_student),
    db: Session = Depends(get_db)
):
    registered_vector = resolve_student_sface_embedding(student, db)
    if registered_vector is None:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={
                "detail": "Face profile is not registered for your account. Please register your face photo before marking attendance.",
                "code": "FACE_NOT_REGISTERED",
            },
        )
    image_bytes = await face_image.read()
    face_vector = extract_single_face_or_raise(image_bytes, "attendance")
    is_match, similarity = verifier.verify_faces(face_vector, registered_vector)
    
    if not is_match:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Face verification failed for {student.roll_number}. Captured photo does not match your registered face ({round(similarity, 1)}%)."
        )
        
    # Check if already marked attendance today
    today = datetime.date.today()
    start_of_day = datetime.datetime.combine(today, datetime.time.min)
    end_of_day = datetime.datetime.combine(today, datetime.time.max)
    
    existing_log = db.query(models.AttendanceLog).filter(
        models.AttendanceLog.student_id == student.id,
        models.AttendanceLog.timestamp >= start_of_day,
        models.AttendanceLog.timestamp <= end_of_day
    ).first()
    
    if existing_log:
        return {
            "status": "success",
            "message": "Attendance was already marked for today.",
            "log": {
                "timestamp": format_datetime(existing_log.timestamp),
                "status": existing_log.status
            }
        }
        
    # Custom late status: let's say after 9:30 AM is Late
    now_time = datetime.datetime.now().time()
    attendance_status = "Present"
    if now_time > datetime.time(9, 30):
        attendance_status = "Late"
        
    new_log = models.AttendanceLog(
        student_id=student.id,
        status=attendance_status,
        device_info=device_info
    )
    db.add(new_log)
    db.commit()
    db.refresh(new_log)
    
    return {
        "status": "success",
        "message": f"Attendance marked successfully as {attendance_status}.",
        "similarity": round(similarity, 1),
        "log": {
            "timestamp": format_datetime(new_log.timestamp),
            "status": new_log.status
        }
    }

@app.post("/api/attendance/mark-kiosk")
async def mark_attendance_kiosk(
    face_image: UploadFile = File(...),
    device_info: Optional[str] = Form(None),
    db: Session = Depends(get_db)
):
    image_bytes = await face_image.read()
    face_vector = extract_single_face_or_raise(image_bytes, "kiosk")
        
    # Retrieve all students from DB and compare only against valid SFace profiles
    students = db.query(models.Student).all()

    best_student = None
    best_similarity = -1.0
    valid_profiles = 0

    for student in students:
        registered_vector = resolve_student_sface_embedding(student, db)
        if registered_vector is None:
            continue
        valid_profiles += 1
        is_match, similarity = verifier.verify_faces(face_vector, registered_vector)
        if is_match and similarity > best_similarity:
            best_similarity = similarity
            best_student = student

    if valid_profiles == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No students have a registered face profile yet. Please register your face first."
        )

    if best_student is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Face does not match any registered student profile."
        )
        
    # Check if already marked attendance today
    today = datetime.date.today()
    start_of_day = datetime.datetime.combine(today, datetime.time.min)
    end_of_day = datetime.datetime.combine(today, datetime.time.max)
    
    existing_log = db.query(models.AttendanceLog).filter(
        models.AttendanceLog.student_id == best_student.id,
        models.AttendanceLog.timestamp >= start_of_day,
        models.AttendanceLog.timestamp <= end_of_day
    ).first()
    
    if existing_log:
        return {
            "status": "success",
            "student_name": best_student.name,
            "roll_number": best_student.roll_number,
            "message": "Attendance already marked for today.",
            "log": {
                "timestamp": format_datetime(existing_log.timestamp),
                "status": existing_log.status
            }
        }
        
    # Late status calculation
    now_time = datetime.datetime.now().time()
    attendance_status = "Present"
    if now_time > datetime.time(9, 30):
        attendance_status = "Late"
        
    new_log = models.AttendanceLog(
        student_id=best_student.id,
        status=attendance_status,
        device_info=device_info
    )
    db.add(new_log)
    db.commit()
    db.refresh(new_log)
    
    return {
        "status": "success",
        "student_name": best_student.name,
        "roll_number": best_student.roll_number,
        "message": f"Attendance marked as {attendance_status} for {best_student.name}.",
        "similarity": round(best_similarity, 1),
        "log": {
            "timestamp": format_datetime(new_log.timestamp),
            "status": new_log.status
        }
    }

# --- ADMIN PANEL ENDPOINTS ---

@app.get("/api/admin/dashboard-stats")
def get_dashboard_stats(
    admin: models.Admin = Depends(auth.get_current_admin),
    db: Session = Depends(get_db)
):
    total_students = db.query(models.Student).count()
    
    today = datetime.date.today()
    start_of_day = datetime.datetime.combine(today, datetime.time.min)
    end_of_day = datetime.datetime.combine(today, datetime.time.max)
    
    today_logs = db.query(models.AttendanceLog).filter(
        models.AttendanceLog.timestamp >= start_of_day,
        models.AttendanceLog.timestamp <= end_of_day
    ).all()
    
    total_present_today = sum(1 for log in today_logs if log.status in ["Present", "Late"])
    total_late_today = sum(1 for log in today_logs if log.status == "Late")
    
    attendance_rate = (total_present_today / total_students * 100) if total_students > 0 else 0.0
    late_rate = (total_late_today / total_present_today * 100) if total_present_today > 0 else 0.0

    return {
        "total_students": total_students,
        "present_today": total_present_today,
        "late_today": total_late_today,
        "attendance_rate": round(attendance_rate, 1),
        "late_rate": round(late_rate, 1)
    }

@app.get("/api/admin/attendance-logs")
def get_attendance_logs(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search: Optional[str] = None,
    admin: models.Admin = Depends(auth.get_current_admin),
    db: Session = Depends(get_db)
):
    query = db.query(models.AttendanceLog).join(models.Student)
    
    if start_date:
        sd = datetime.datetime.strptime(start_date, "%Y-%m-%d")
        query = query.filter(models.AttendanceLog.timestamp >= sd)
    if end_date:
        ed = datetime.datetime.strptime(end_date, "%Y-%m-%d") + datetime.timedelta(days=1)
        query = query.filter(models.AttendanceLog.timestamp < ed)
        
    if search:
        search_filter = f"%{search}%"
        query = query.filter(
            (models.Student.name.like(search_filter)) | 
            (models.Student.roll_number.like(search_filter))
        )
        
    logs = query.order_by(models.AttendanceLog.timestamp.desc()).all()
    
    return [
        {
            "id": log.id,
            "student_id": log.student_id,
            "student_name": log.student.name,
            "roll_number": log.student.roll_number,
            "email": log.student.email,
            "status": log.status,
            "timestamp": format_datetime(log.timestamp),
            "device_info": log.device_info
        }
        for log in logs
    ]

@app.get("/api/admin/students")
def get_all_students(
    admin: models.Admin = Depends(auth.get_current_admin),
    db: Session = Depends(get_db)
):
    students = db.query(models.Student).order_by(models.Student.roll_number).all()
    
    result = []
    for s in students:
        # Calculate individual student stats
        logs = s.attendance_logs
        total = len(logs)
        present = sum(1 for log in logs if log.status in ["Present", "Late"])
        att_rate = (present / total * 100) if total > 0 else 0.0
        has_valid_sface = has_valid_face_profile(s, db)
        
        result.append({
            "id": s.id,
            "roll_number": s.roll_number,
            "name": s.name,
            "email": s.email,
            "registered_at": format_datetime(s.registered_at),
            "face_registered": has_valid_sface,
            "has_photo": get_student_photo_abs_path(s) is not None,
            "attendance_rate": round(att_rate, 1)
        })
        
    return result

@app.get("/api/admin/students/{student_id}/photo")
def get_admin_student_photo(
    student_id: int,
    admin: models.Admin = Depends(auth.get_current_admin),
    db: Session = Depends(get_db)
):
    student = db.query(models.Student).filter(models.Student.id == student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
    abs_path = get_student_photo_abs_path(student)
    if not abs_path:
        raise HTTPException(status_code=404, detail="Registered photo not found")
    return FileResponse(abs_path, media_type="image/jpeg")

@app.get("/api/admin/admins")
def get_all_admins(
    admin: models.Admin = Depends(auth.get_current_admin),
    db: Session = Depends(get_db)
):
    admins = db.query(models.Admin).order_by(models.Admin.username).all()
    return [
        {
            "id": a.id,
            "username": a.username,
            "email": a.email,
            "created_at": format_datetime(a.created_at)
        }
        for a in admins
    ]

@app.delete("/api/admin/students/{student_id}")
def delete_student(
    student_id: int,
    admin: models.Admin = Depends(auth.get_current_admin),
    db: Session = Depends(get_db)
):
    student = db.query(models.Student).filter(models.Student.id == student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")

    photo_path = get_student_photo_abs_path(student)
    db.delete(student)
    db.commit()
    if photo_path and os.path.isfile(photo_path):
        os.remove(photo_path)
    return {"message": f"Student {student.name} deleted successfully"}

# Mount frontend files at the root
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
