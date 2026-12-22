
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from backend.services.detection_service import DetectionService


app = FastAPI(
    title="RoadGuard API",
    description="AI-powered Road Safety and Incident Intelligence System",
    version="1.0.0"
)

detection_service = DetectionService()


@app.get("/")
def home():
    return {
        "message": "Welcome to RoadGuard API!",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "RoadGuard",
        "model": "loaded"
    }


@app.post("/detect")
async def detect_road_damage(file: UploadFile = File(...)):
    allowed_types = {"image/jpeg", "image/png", "image/jpg"}

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG images are supported"
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty"
        )

    image_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    detections = detection_service.detect(image)

    return {
        "filename": file.filename,
        "total_detections": len(detections),
        "detections": detections
    }
