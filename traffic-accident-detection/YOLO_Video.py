"""
Детекция ДТП и транспорта на изображениях/видео.

Как работает детекция ДТП:
- Используется кастомная YOLOv8-модель (best-versi-1.pt / yolov8m-dataset-7000-300.pt),
  обученная на датасете фотографий аварий. Один класс: "Accident".
- YOLO прогоняет изображение через нейросеть один раз ("You Only Look Once") и выдаёт
  bounding boxes с confidence score (0–1) — насколько уверена в каждом ДТП.
- Отображаются только боксы с conf > ACCIDENT_CONF (сейчас 0.2).

Параметры точности: conf, imgsz, augment — см. ACCIDENT_CONF, ACCIDENT_IMGSZ, ACCIDENT_AUGMENT.
"""
from ultralytics import YOLO
import cv2
import math
import os
from image_email import SendMail  # Uncomment for alert to email

# COCO class IDs для транспорта: bicycle=1, car=2, motorcycle=3, bus=5, truck=7
VEHICLE_CLASS_IDS = {1, 2, 3, 5, 7}
COLOR_VEHICLE = (0, 255, 100)   # зелёный - машины
COLOR_ACCIDENT = (0, 100, 255)  # оранжевый - ДТП

# Параметры детекции ДТП (подстрой под свой случай):
# conf: ниже = больше срабатываний (может быть больше ложных), выше = строже
# imgsz: больше = лучше детали, но медленнее
# augment: TTA — предсказание на нескольких масштабах/зеркалах, повышает точность
ACCIDENT_CONF = 0.2       # порог уверенности (0.2 = ловим больше реальных аварий)
ACCIDENT_IMGSZ = 1024     # размер входа (1024 даёт лучше детали чем 640)
ACCIDENT_AUGMENT = True   # test-time augmentation для устойчивости

# Модели загружаются один раз при первом использовании
_vehicle_model = None
_accident_model = None


def _get_vehicle_model():
    global _vehicle_model
    if _vehicle_model is None:
        _vehicle_model = YOLO("yolov8n.pt")
    return _vehicle_model


def _get_accident_model():
    """Модель ДТП: обучена на датасете аварий, детектирует класс 'Accident'.
    best-versi-1.pt — лучший чекпоинт при обучении (часто точнее последней эпохи)."""
    global _accident_model
    if _accident_model is None:
        # best-versi-1.pt — best checkpoint, yolov8m — fallback
        for w in ["YOLO-Weights/best-versi-1.pt", "YOLO-Weights/yolov8m-dataset-7000-300.pt"]:
            if os.path.exists(w):
                _accident_model = YOLO(w)
                break
        else:
            _accident_model = YOLO("YOLO-Weights/yolov8m-dataset-7000-300.pt")
    return _accident_model


def _draw_box(frame, x1, y1, x2, y2, label, color, thickness=2):
    """Рисует рамку и подпись на кадре."""
    t_size = cv2.getTextSize(label, 0, fontScale=0.6, thickness=1)[0]
    c2 = x1 + t_size[0], y1 - t_size[1] - 4
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    cv2.rectangle(frame, (x1, y1), c2, color, -1, cv2.LINE_AA)
    cv2.putText(frame, label, (x1, y1 - 2), 0, 0.6, [255, 255, 255], thickness=1, lineType=cv2.LINE_AA)


def process_image(file_path):
    """Детекция на изображении: транспорт (зелёные рамки) + ДТП (оранжевые рамки)."""
    img = cv2.imread(file_path)
    if img is None:
        # Fallback: cv2 не смог прочитать — используем predict напрямую
        yolo = _get_accident_model()
        return yolo.predict(
            file_path, save=True, imgsz=ACCIDENT_IMGSZ, conf=ACCIDENT_CONF,
            augment=ACCIDENT_AUGMENT
        )

    # 1. Детекция транспорта
    vehicle_model = _get_vehicle_model()
    vehicle_results = vehicle_model(img, stream=True, conf=0.35, verbose=False)
    for r in vehicle_results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if cls in VEHICLE_CLASS_IDS:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = math.ceil((box.conf[0] * 100)) / 100
                label = f"{r.names[cls]} {conf}"
                _draw_box(img, x1, y1, x2, y2, label, COLOR_VEHICLE, 2)

    # 2. Детекция ДТП (imgsz, augment — для лучшей точности)
    accident_model = _get_accident_model()
    accident_results = accident_model(
        img, stream=True, conf=ACCIDENT_CONF, imgsz=ACCIDENT_IMGSZ,
        augment=ACCIDENT_AUGMENT, verbose=False
    )
    for r in accident_results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = math.ceil((box.conf[0] * 100)) / 100
            _draw_box(img, x1, y1, x2, y2, f"Accident {conf}", COLOR_ACCIDENT, 3)

    # Сохраняем в runs/detect/predict{N}
    os.makedirs("runs/detect", exist_ok=True)
    subfolders = [f for f in os.listdir("runs/detect") if f.startswith("predict")]
    nums = [int(f.replace("predict", "")) for f in subfolders if f.replace("predict", "").isdigit()]
    next_num = max(nums, default=0) + 1
    out_dir = f"runs/detect/predict{next_num}"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, os.path.basename(file_path))
    cv2.imwrite(out_path, img)
    return [None]  # для совместимости с flaskapp


def webcam_detection(frame):
    # 1. Детекция транспорта (машины, грузовики, автобусы и т.д.) — зелёные рамки
    vehicle_model = _get_vehicle_model()
    vehicle_results = vehicle_model(frame, stream=True, conf=0.35, verbose=False)
    for r in vehicle_results:
        boxes = r.boxes
        for box in boxes:
            cls = int(box.cls[0])
            if cls in VEHICLE_CLASS_IDS:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                conf = math.ceil((box.conf[0] * 100)) / 100
                class_name = r.names[cls]
                label = f"{class_name} {conf}"
                _draw_box(frame, x1, y1, x2, y2, label, COLOR_VEHICLE, 2)

    # 2. Детекция ДТП — оранжевые рамки (augment выключен для webcam — скорость)
    accident_model = _get_accident_model()
    accident_results = accident_model(
        frame, stream=True, conf=ACCIDENT_CONF, imgsz=640, verbose=False
    )
    for r in accident_results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            conf = math.ceil((box.conf[0] * 100)) / 100
            label = f"Accident {conf}"
            _draw_box(frame, x1, y1, x2, y2, label, COLOR_ACCIDENT, 3)

    yield frame                
  
 

def video_detection(path_x):
    video_capture = path_x
    print(path_x)
    # Create a Webcam Object
    cap = cv2.VideoCapture(video_capture)
    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))

    # out = cv2.VideoWriter(
    #     file_name + ".mp4",
    #     cv2.VideoWriter_fourcc("M", "J", "P", "G"),
    #     10,
    #     (frame_width, frame_height),
    # )

    global alert_var
    # Define the codec and create VideoWriter object

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter("output.mp4", fourcc, 10.0, (frame_width, frame_height))

    vehicle_model = _get_vehicle_model()
    accident_model = _get_accident_model()

    while True:
        success, img = cap.read()
        if not success:
             exit()

        # 1. Детекция транспорта — зелёные рамки
        vehicle_results = vehicle_model(img, stream=True, conf=0.35, verbose=False)
        for r in vehicle_results:
            boxes = r.boxes
            for box in boxes:
                cls = int(box.cls[0])
                if cls in VEHICLE_CLASS_IDS:
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    conf = math.ceil((box.conf[0] * 100)) / 100
                    class_name = r.names[cls]
                    label = f"{class_name} {conf}"
                    _draw_box(img, x1, y1, x2, y2, label, COLOR_VEHICLE, 2)

        # 2. Детекция ДТП — augment=False для видео (иначе очень медленно)
        accident_results = accident_model(
            img, stream=True, conf=ACCIDENT_CONF, imgsz=640, verbose=False
        )
        for r in accident_results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                conf = math.ceil((box.conf[0] * 100)) / 100
                label = f"Accident {conf}"
                _draw_box(img, x1, y1, x2, y2, label, COLOR_ACCIDENT, 3)

        yield img
        cv2.imshow("result", img)
        out.write(img)

        if cv2.waitKey(1) & 0xFF == ord("1"):
            break
    out.release()
    print(":::Video Write Completed")

cv2.destroyAllWindows()

