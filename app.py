from pathlib import Path
from uuid import uuid4

import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fire_model.pt"
PREVIEW_DIR = BASE_DIR / "previews"
VIDEO_OUT_DIR = BASE_DIR / "outputs"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

# Load YOLO model once at startup
model = YOLO(str(MODEL_PATH))

app = FastAPI(title="Fire Detection Platform")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def detect_fire_in_video(
    video_path: Path,
    frame_skip: int = 3,
    conf_threshold: float = 0.4,
):
    """
    Analyze a video and return detailed statistics about fire detection.

    Returns dict with:
      - fire_detected: bool
      - frames_total: int
      - frames_processed: int
      - frames_with_fire: int
      - max_confidence: float
      - best_frame_confidence: float
      - preview_name: str | None
      - threshold: float
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "fire_detected": False,
            "frames_total": 0,
            "frames_processed": 0,
            "frames_with_fire": 0,
            "max_confidence": 0.0,
            "best_frame_confidence": 0.0,
            "preview_name": None,
            "video_name": None,
            "threshold": conf_threshold,
        }

    frame_idx = 0
    frames_total = 0
    frames_processed = 0
    frames_with_fire = 0
    max_confidence = 0.0
    best_frame_confidence = 0.0
    best_frame = None
    fire_detected = False

    # Prepare video writer lazily after first frame
    VIDEO_OUT_DIR.mkdir(exist_ok=True)
    video_name = f"{uuid4().hex}.mp4"
    out_path = VIDEO_OUT_DIR / video_name
    out_writer = None

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frames_total += 1

            if out_writer is None:
                height, width = frame.shape[:2]
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not fps or fps <= 0:
                    fps = 25.0
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out_writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

            annotated = frame.copy()

            # Skip some frames to speed up processing
            if frame_idx % frame_skip != 0:
                frame_idx += 1
                # still write original frame (without extra detections)
                out_writer.write(annotated)
                continue

            frame_idx += 1
            frames_processed += 1

            # Run YOLO inference
            results = model(frame, stream=True)
            for info in results:
                boxes = info.boxes
                for box in boxes:
                    confidence = float(box.conf[0])
                    cls = int(box.cls[0])
                    max_confidence = max(max_confidence, confidence)
                    # This model has single class "fire" at index 0
                    if cls == 0 and confidence >= conf_threshold:
                        fire_detected = True
                        frames_with_fire += 1
                        if confidence > best_frame_confidence:
                            best_frame_confidence = confidence
                            best_frame = frame.copy()

                        x1, y1, x2, y2 = box.xyxy[0]
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        label = f"fire {confidence*100:.1f}%"
                        cv2.putText(
                            annotated,
                            label,
                            (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2,
                            cv2.LINE_AA,
                        )

            if out_writer is not None:
                out_writer.write(annotated)
    finally:
        cap.release()
        if out_writer is not None:
            out_writer.release()

    preview_name = None
    if best_frame is not None:
        PREVIEW_DIR.mkdir(exist_ok=True)
        preview_name = f"{uuid4().hex}.jpg"
        preview_path = PREVIEW_DIR / preview_name
        # Save BGR frame as JPEG
        cv2.imwrite(str(preview_path), best_frame)

    return {
        "fire_detected": fire_detected,
        "frames_total": frames_total,
        "frames_processed": frames_processed,
        "frames_with_fire": frames_with_fire,
        "max_confidence": round(max_confidence, 3),
        "best_frame_confidence": round(best_frame_confidence, 3),
        "preview_name": preview_name,
        "video_name": video_name if frames_total > 0 else None,
        "threshold": conf_threshold,
    }


def detect_fire_in_image(
    image_path: Path,
    conf_threshold: float = 0.4,
):
    """
    Analyze a single image and return fire detection stats.
    Saves an annotated image preview if fire is detected.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        return {
            "fire_detected": False,
            "max_confidence": 0.0,
            "preview_name": None,
            "threshold": conf_threshold,
        }

    max_confidence = 0.0
    fire_detected = False
    annotated = image.copy()

    results = model(image, stream=True)
    for info in results:
        boxes = info.boxes
        for box in boxes:
            confidence = float(box.conf[0])
            cls = int(box.cls[0])
            max_confidence = max(max_confidence, confidence)
            if cls == 0 and confidence >= conf_threshold:
                fire_detected = True
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
                label = f"fire {confidence*100:.1f}%"
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

    preview_name = None
    if fire_detected:
        PREVIEW_DIR.mkdir(exist_ok=True)
        preview_name = f"{uuid4().hex}.jpg"
        preview_path = PREVIEW_DIR / preview_name
        cv2.imwrite(str(preview_path), annotated)

    return {
        "fire_detected": fire_detected,
        "max_confidence": round(max_confidence, 3),
        "preview_name": preview_name,
        "threshold": conf_threshold,
    }


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    """Serve a minimal single-page frontend."""
    html_path = BASE_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="Frontend file not found.")
    return html_path.read_text(encoding="utf-8")


@app.post("/analyze")
async def analyze_video(
    file: UploadFile = File(...),
    sensitivity: float = Form(0.4),
):
    """
    Receive a video file and determine if it contains fire.
    Returns JSON: {"fire_detected": bool, "stats": {...}}
    """
    if not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Please upload a video file.")

    temp_dir = BASE_DIR / "uploads"
    temp_dir.mkdir(exist_ok=True)

    temp_path = temp_dir / file.filename

    # Clamp sensitivity to a safe range
    conf_threshold = max(0.1, min(sensitivity, 0.9))

    try:
        with temp_path.open("wb") as f:
            content = await file.read()
            f.write(content)

        stats = detect_fire_in_video(temp_path, conf_threshold=conf_threshold)
        return {
            "fire_detected": stats["fire_detected"],
            "stats": stats,
        }
    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.post("/analyze-image")
async def analyze_image(
    file: UploadFile = File(...),
    sensitivity: float = Form(0.4),
):
    """
    Receive an image file and determine if it contains fire.
    Returns JSON: {"fire_detected": bool, "stats": {...}}
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    temp_dir = BASE_DIR / "uploads"
    temp_dir.mkdir(exist_ok=True)

    temp_path = temp_dir / file.filename

    conf_threshold = max(0.1, min(sensitivity, 0.9))

    try:
        with temp_path.open("wb") as f:
            content = await file.read()
            f.write(content)

        stats = detect_fire_in_image(temp_path, conf_threshold=conf_threshold)
        return {
            "fire_detected": stats["fire_detected"],
            "stats": stats,
        }
    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/preview/{filename}")
async def get_preview(filename: str):
    """Return saved best-fire frame preview image."""
    preview_path = PREVIEW_DIR / filename
    if not preview_path.exists():
        raise HTTPException(status_code=404, detail="Preview not found.")
    return FileResponse(preview_path, media_type="image/jpeg")


@app.get("/video/{filename}")
async def get_video(filename: str):
    """Return annotated output video with highlighted fire regions."""
    video_path = VIDEO_OUT_DIR / filename
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video not found.")
    return FileResponse(video_path, media_type="video/mp4")

