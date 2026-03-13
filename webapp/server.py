#!/usr/bin/env python3
"""
Intel NCS2 Vision Demo - Web Application
Interfaz web para ejecutar modelos de visión en el NCS2 con cámaras en vivo.
"""

import asyncio
import json
import subprocess
import threading
import time
from pathlib import Path
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ── Paths ──
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"
LABELS_DIR = BASE_DIR
STATIC_DIR = Path(__file__).parent / "static"

# ── COCO labels ──
COCO_LABELS = []
IMAGENET_LABELS = []


def _load_labels():
    global COCO_LABELS, IMAGENET_LABELS
    coco_path = LABELS_DIR / "coco_labels.txt"
    inet_path = LABELS_DIR / "imagenet_classes.txt"
    if coco_path.exists():
        COCO_LABELS = [l.strip() for l in coco_path.read_text().splitlines() if l.strip()]
    if inet_path.exists():
        IMAGENET_LABELS = [l.strip() for l in inet_path.read_text().splitlines() if l.strip()]


# ── OpenVINO ──
from openvino.runtime import Core

ov_core = Core()

# ── Pose constants ──
POSE_KEYPOINTS = [
    "nariz", "ojo_izq", "ojo_der", "oreja_izq", "oreja_der",
    "hombro_izq", "hombro_der", "codo_izq", "codo_der",
    "muneca_izq", "muneca_der", "cadera_izq", "cadera_der",
    "rodilla_izq", "rodilla_der", "tobillo_izq", "tobillo_der",
]
POSE_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]
POSE_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (128, 0, 255), (255, 128, 0), (0, 128, 255), (128, 255, 0),
    (255, 0, 128), (0, 255, 128), (128, 128, 255), (255, 128, 128), (128, 255, 128),
    (200, 200, 0), (0, 200, 200),
]

# ── Detection colors ──
DET_COLORS = [
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255),
    (49, 210, 207), (10, 249, 72), (23, 204, 146), (134, 219, 61),
    (182, 219, 61), (255, 225, 51), (255, 178, 51), (255, 80, 0),
    (255, 8, 0), (255, 0, 100), (255, 0, 200), (180, 0, 255),
]


# ── Model wrappers ──
class ModelBase:
    """Base class for NCS2 models."""
    name: str = ""
    compiled = None

    def preprocess(self, frame):
        raise NotImplementedError

    def postprocess(self, frame, result):
        raise NotImplementedError

    def compile(self, device="MYRIAD"):
        raise NotImplementedError


class ClassifyModel(ModelBase):
    name = "classify"
    display_name = "Clasificacion (SqueezeNet)"

    def compile(self, device="MYRIAD"):
        path = MODELS_DIR / "squeezenet1.1" / "squeezenet1.1.onnx"
        model = ov_core.read_model(str(path))
        self.compiled = ov_core.compile_model(model, device)
        self.input_layer = self.compiled.input(0)
        self.output_layer = self.compiled.output(0)

    def preprocess(self, frame):
        resized = cv2.resize(frame, (224, 224))
        blob = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        mean = np.array([0.485, 0.456, 0.406]) * 255.0
        std = np.array([0.229, 0.224, 0.225]) * 255.0
        blob = (blob - mean) / std
        return np.transpose(blob, (2, 0, 1))[np.newaxis].astype(np.float32)

    def postprocess(self, frame, result):
        output = result[self.output_layer].flatten()
        e_x = np.exp(output - np.max(output))
        probs = e_x / e_x.sum()
        top5 = np.argsort(probs)[-5:][::-1]

        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (380, 30 + 24 * 5), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        for i, idx in enumerate(top5):
            label = IMAGENET_LABELS[idx] if idx < len(IMAGENET_LABELS) else f"class_{idx}"
            text = f"{label}: {probs[idx]*100:.1f}%"
            color = (0, 255, 0) if i == 0 else (200, 200, 200)
            cv2.putText(frame, text, (14, 30 + i * 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, color, 1, cv2.LINE_AA)
        return frame


class YoloModel(ModelBase):
    name = "yolo"
    display_name = "Deteccion Objetos (YOLOv8n)"

    def compile(self, device="MYRIAD"):
        path = MODELS_DIR / "yolov8n" / "yolov8n.onnx"
        model = ov_core.read_model(str(path))
        self.compiled = ov_core.compile_model(model, device)
        self.output_layer = self.compiled.output(0)

    def _letterbox(self, img):
        h, w = img.shape[:2]
        r = min(640 / h, 640 / w)
        new_w, new_h = int(round(w * r)), int(round(h * r))
        dw = (640 - new_w) / 2
        dh = (640 - new_h) / 2
        img = cv2.resize(img, (new_w, new_h))
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return img, r, (dw, dh)

    def preprocess(self, frame):
        img, self._ratio, self._pad = self._letterbox(frame)
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.transpose(blob, (2, 0, 1))[np.newaxis]

    def postprocess(self, frame, result):
        preds = result[self.output_layer][0].T
        boxes_xywh = preds[:, :4]
        scores_all = preds[:, 4:]
        class_ids = np.argmax(scores_all, axis=1)
        confidences = scores_all[np.arange(len(class_ids)), class_ids]
        mask = confidences > 0.35
        if mask.sum() == 0:
            return frame

        boxes_xywh = boxes_xywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        boxes = np.zeros_like(boxes_xywh)
        boxes[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
        boxes[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
        boxes[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
        boxes[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

        r, (dw, dh) = self._ratio, self._pad
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - dw) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - dh) / r

        keep = self._nms(boxes, confidences)
        for k in keep:
            b = boxes[k].astype(int)
            cls = class_ids[k]
            label = COCO_LABELS[cls] if cls < len(COCO_LABELS) else f"c{cls}"
            color = DET_COLORS[cls % len(DET_COLORS)]
            cv2.rectangle(frame, (b[0], b[1]), (b[2], b[3]), color, 2)
            text = f"{label} {confidences[k]:.0%}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (b[0], b[1] - th - 8), (b[0] + tw + 4, b[1]), color, -1)
            cv2.putText(frame, text, (b[0] + 2, b[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return frame

    @staticmethod
    def _nms(boxes, scores, iou_thr=0.45):
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            order = order[np.where(iou <= iou_thr)[0] + 1]
        return keep


class FaceModel(ModelBase):
    name = "face"
    display_name = "Deteccion Caras (Ultra-Light)"

    def compile(self, device="MYRIAD"):
        path = MODELS_DIR / "face-detection" / "face-det-320.onnx"
        model = ov_core.read_model(str(path))
        self.compiled = ov_core.compile_model(model, device)
        self.out_scores = self.compiled.output(0)
        self.out_boxes = self.compiled.output(1)

    def preprocess(self, frame):
        resized = cv2.resize(frame, (320, 240))
        blob = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = (blob - 127.0) / 128.0
        return np.transpose(blob, (2, 0, 1))[np.newaxis]

    def postprocess(self, frame, result):
        scores = result[self.out_scores][0]
        boxes = result[self.out_boxes][0]
        h, w = frame.shape[:2]
        face_scores = scores[:, 1]
        mask = face_scores > 0.7

        if mask.sum() > 0:
            det_scores = face_scores[mask]
            det_boxes = boxes[mask]
            keep = YoloModel._nms(det_boxes, det_scores, 0.3)
            for k in keep:
                b = det_boxes[k]
                x1 = max(0, int(b[0] * w))
                y1 = max(0, int(b[1] * h))
                x2 = min(w, int(b[2] * w))
                y2 = min(h, int(b[3] * h))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                text = f"Cara {det_scores[k]:.0%}"
                cv2.putText(frame, text, (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)

            # Count overlay
            overlay = frame.copy()
            cv2.rectangle(overlay, (8, 8), (180, 36), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            cv2.putText(frame, f"Caras: {len(keep)}", (14, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
        return frame


class PoseModel(ModelBase):
    name = "pose"
    display_name = "Pose Humana (MoveNet)"

    def compile(self, device="MYRIAD"):
        path = MODELS_DIR / "human-pose" / "movenet-lightning.onnx"
        model = ov_core.read_model(str(path))
        self.compiled = ov_core.compile_model(model, device)
        self.output_layer = self.compiled.output(0)

    def preprocess(self, frame):
        resized = cv2.resize(frame, (192, 192))
        blob = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.int32)
        return blob[np.newaxis]

    def postprocess(self, frame, result):
        keypoints = result[self.output_layer][0, 0]
        h, w = frame.shape[:2]
        kp_coords = []
        for i, kp in enumerate(keypoints):
            y, x, conf = kp
            px, py = int(x * w), int(y * h)
            kp_coords.append((px, py, conf))
            if conf > 0.3:
                cv2.circle(frame, (px, py), 5, POSE_COLORS[i % len(POSE_COLORS)], -1)
                cv2.circle(frame, (px, py), 7, (255, 255, 255), 1)

        for (a, b) in POSE_SKELETON:
            if kp_coords[a][2] > 0.3 and kp_coords[b][2] > 0.3:
                pt1 = (kp_coords[a][0], kp_coords[a][1])
                pt2 = (kp_coords[b][0], kp_coords[b][1])
                cv2.line(frame, pt1, pt2, (0, 255, 255), 2, cv2.LINE_AA)

        return frame


# ── Available models ──
ALL_MODELS = {
    "classify": ClassifyModel(),
    "yolo": YoloModel(),
    "face": FaceModel(),
    "pose": PoseModel(),
}

# ── Pipeline state ──
class Pipeline:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.camera_path = None
        self.model_name = None
        self.model: ModelBase = None
        self.cap = None
        self.rpicam_proc = None
        self.frame = None
        self.frame_ready = threading.Event()
        self.fps = 0.0
        self.infer_ms = 0.0
        self.thread = None
        self.stop_event = threading.Event()

    def start(self, camera_path: str, model_name: str, device: str = "MYRIAD"):
        with self.lock:
            if self.running:
                self._stop_internal()

            self.camera_path = camera_path
            self.model_name = model_name
            self.stop_event.clear()

            # Compile model
            self.model = ALL_MODELS[model_name]
            if self.model.compiled is None or True:  # recompile each time for device switch
                self.model.compile(device)

            # Open camera
            is_csi = "unicam" in camera_path or camera_path.startswith("csi")
            if is_csi:
                self._start_csi(camera_path)
            else:
                dev = camera_path
                self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
                # Try MJPEG first for USB cameras
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.cap.set(cv2.CAP_PROP_FPS, 30)
                if not self.cap.isOpened():
                    raise RuntimeError(f"No se pudo abrir la camara {dev}")

            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _start_csi(self, camera_path):
        """Start CSI camera capture using rpicam-vid piped to FFmpeg -> raw frames."""
        # Use rpicam-vid to capture and pipe raw frames via ffmpeg
        cmd_rpicam = [
            "rpicam-vid", "-t", "0",
            "--width", "640", "--height", "480",
            "--framerate", "30",
            "--codec", "yuv420",
            "-o", "-",
            "--flush",
        ]
        cmd_ffmpeg = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-pix_fmt", "yuv420p",
            "-s", "640x480",
            "-r", "30",
            "-i", "pipe:0",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-v", "error",
            "pipe:1",
        ]
        self.rpicam_proc = subprocess.Popen(cmd_rpicam, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.ffmpeg_proc = subprocess.Popen(cmd_ffmpeg, stdin=self.rpicam_proc.stdout,
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.cap = None
        self._csi_frame_size = 640 * 480 * 3

    def _read_frame(self):
        """Read one frame from camera (USB or CSI)."""
        if self.cap is not None:
            ret, frame = self.cap.read()
            return frame if ret else None
        elif hasattr(self, 'ffmpeg_proc') and self.ffmpeg_proc:
            raw = self.ffmpeg_proc.stdout.read(self._csi_frame_size)
            if len(raw) == self._csi_frame_size:
                return np.frombuffer(raw, dtype=np.uint8).reshape(480, 640, 3)
        return None

    def _loop(self):
        """Main capture + inference loop."""
        fps_counter = 0
        fps_timer = time.time()

        while not self.stop_event.is_set():
            frame = self._read_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            # Inference
            t0 = time.time()
            blob = self.model.preprocess(frame)
            result = self.model.compiled([blob])
            self.infer_ms = (time.time() - t0) * 1000

            # Annotate
            annotated = self.model.postprocess(frame, result)

            # FPS overlay
            fps_counter += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                self.fps = fps_counter / elapsed
                fps_counter = 0
                fps_timer = time.time()

            info = f"NCS2 | {self.infer_ms:.0f}ms | {self.fps:.1f}fps"
            overlay = annotated.copy()
            h = annotated.shape[0]
            cv2.rectangle(overlay, (4, h - 32), (280, h - 4), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)
            cv2.putText(annotated, info, (10, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)

            self.frame = annotated
            self.frame_ready.set()

        self._cleanup()

    def _cleanup(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if hasattr(self, 'rpicam_proc') and self.rpicam_proc:
            self.rpicam_proc.terminate()
            self.rpicam_proc = None
        if hasattr(self, 'ffmpeg_proc') and self.ffmpeg_proc:
            self.ffmpeg_proc.terminate()
            self.ffmpeg_proc = None

    def _stop_internal(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5)
        self.running = False
        self.frame = None

    def stop(self):
        with self.lock:
            self._stop_internal()

    def get_jpeg(self):
        if self.frame is not None:
            _, buf = cv2.imencode('.jpg', self.frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return buf.tobytes()
        return None


pipeline = Pipeline()

# ── Camera discovery ──
def discover_cameras():
    """Discover connected cameras."""
    cameras = []
    try:
        out = subprocess.check_output(["v4l2-ctl", "--list-devices"],
                                      stderr=subprocess.STDOUT, text=True)
        current_name = ""
        for line in out.splitlines():
            if not line.startswith("\t"):
                current_name = line.strip().rstrip(":")
            else:
                dev = line.strip()
                if not dev.startswith("/dev/video"):
                    continue
                # Filter out codec/ISP/virtual devices
                skip = any(x in current_name.lower() for x in
                           ["bcm2835", "codec", "isp", "rpi-hevc", "rpivid"])
                if skip:
                    continue
                # Only first /dev/videoN per device (skip metadata nodes)
                num = int(dev.replace("/dev/video", ""))
                if num % 2 == 0:  # even = capture, odd = metadata
                    cam_type = "CSI" if "unicam" in current_name.lower() else "USB"
                    cameras.append({
                        "path": dev,
                        "name": current_name,
                        "type": cam_type,
                    })
    except Exception:
        pass
    return cameras


# ── FastAPI app ──
@asynccontextmanager
async def lifespan(app):
    _load_labels()
    yield
    pipeline.stop()


app = FastAPI(title="NCS2 Vision Demo", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    return (STATIC_DIR / "index.html").read_text()


@app.get("/api/cameras")
async def api_cameras():
    return discover_cameras()


@app.get("/api/models")
async def api_models():
    return [
        {"id": k, "name": v.display_name,
         "available": v.__class__.__name__ != "ModelBase"}
        for k, v in ALL_MODELS.items()
    ]


@app.get("/api/devices")
async def api_devices():
    return ov_core.available_devices


@app.post("/api/pipeline/start")
async def api_start(camera: str, model: str, device: str = "MYRIAD"):
    if model not in ALL_MODELS:
        return JSONResponse({"error": f"Modelo '{model}' no existe"}, 400)
    try:
        pipeline.start(camera, model, device)
        return {"status": "running", "camera": camera, "model": model, "device": device}
    except Exception as e:
        return JSONResponse({"error": str(e)}, 500)


@app.post("/api/pipeline/stop")
async def api_stop():
    pipeline.stop()
    return {"status": "stopped"}


@app.get("/api/pipeline/status")
async def api_status():
    return {
        "running": pipeline.running,
        "camera": pipeline.camera_path,
        "model": pipeline.model_name,
        "fps": round(pipeline.fps, 1),
        "infer_ms": round(pipeline.infer_ms, 1),
    }


@app.get("/api/stream")
async def mjpeg_stream():
    """MJPEG stream of annotated frames."""
    def generate():
        while pipeline.running:
            pipeline.frame_ready.wait(timeout=1.0)
            pipeline.frame_ready.clear()
            jpeg = pipeline.get_jpeg()
            if jpeg:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
            else:
                time.sleep(0.03)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/snapshot")
async def snapshot():
    """Single JPEG frame."""
    jpeg = pipeline.get_jpeg()
    if jpeg:
        return StreamingResponse(iter([jpeg]), media_type="image/jpeg")
    return JSONResponse({"error": "No hay frame disponible"}, 404)


# ── Benchmark endpoint ──
@app.get("/api/benchmark")
async def api_benchmark(model: str = "classify", device: str = "MYRIAD", iterations: int = 30):
    """Run a quick benchmark for the specified model."""
    if model not in ALL_MODELS:
        return JSONResponse({"error": f"Modelo '{model}' no existe"}, 400)

    m = ALL_MODELS[model]
    try:
        m.compile(device)
    except Exception as e:
        return JSONResponse({"error": str(e)}, 500)

    # Synthetic input
    dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    blob = m.preprocess(dummy)

    # Warmup
    for _ in range(5):
        m.compiled([blob])

    times = []
    for _ in range(iterations):
        t0 = time.time()
        m.compiled([blob])
        times.append((time.time() - t0) * 1000)

    times = np.array(times)
    return {
        "model": model,
        "device": device,
        "iterations": iterations,
        "mean_ms": round(float(times.mean()), 1),
        "min_ms": round(float(times.min()), 1),
        "max_ms": round(float(times.max()), 1),
        "std_ms": round(float(times.std()), 1),
        "fps": round(1000 / float(times.mean()), 1),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8081)
