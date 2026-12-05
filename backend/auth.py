import os
from datetime import datetime, timedelta
from typing import Optional
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy.orm import Session
import models
from database import get_db

# Secret key to sign JWT tokens. In production, load this from environment variables.
SECRET_KEY = os.getenv("JWT_SECRET_KEY", "supersecretkeyforfaceauthattendancesystem12345!")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 120

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="api/auth/login")

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password: str) -> str:
    return pwd_context.hash(password)

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


def create_face_setup_token(student_id: int) -> str:
    """Creates a short-lived token scoped strictly to registering a missing face profile."""
    return create_access_token(
        data={"sub": str(student_id), "role": "student_face_setup"},
        expires_delta=timedelta(minutes=15),
    )


def verify_face_setup_token(token: str) -> int:
    """Validates a face-setup token and returns the associated student ID."""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired face registration session. Please verify your password again.",
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("sub")
        role = payload.get("role")
        if user_id is None or role != "student_face_setup":
            raise credentials_exception
        return int(user_id)
    except (JWTError, ValueError):
        raise credentials_exception

def get_current_user_from_token(token: str = Depends(oauth2_scheme)) -> dict:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id: str = payload.get("sub")
        role: str = payload.get("role")
        if user_id is None or role is None:
            raise credentials_exception
        return {"user_id": int(user_id), "role": role}
    except JWTError:
        raise credentials_exception

def get_current_student(user_data: dict = Depends(get_current_user_from_token), db: Session = Depends(get_db)):
    if user_data["role"] != "student":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access forbidden: Not a student")
    student = db.query(models.Student).filter(models.Student.id == user_data["user_id"]).first()
    if not student:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Student not found")
    return student

def get_current_admin(user_data: dict = Depends(get_current_user_from_token), db: Session = Depends(get_db)):
    if user_data["role"] != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access forbidden: Not an admin")
    admin = db.query(models.Admin).filter(models.Admin.id == user_data["user_id"]).first()
    if not admin:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Admin not found")
    return admin
