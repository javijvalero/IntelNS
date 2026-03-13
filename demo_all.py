#!/usr/bin/env python3
"""
Demo completo de Intel NCS2 - Múltiples modelos de visión artificial.

Modelos:
  1. SqueezeNet 1.1  - Clasificación de imágenes (1000 clases ImageNet)
  2. YOLOv8n         - Detección de objetos (80 clases COCO)
  3. Face Detection   - Detección de caras (ultra-ligero, 1MB)
  4. MoveNet Lightning - Estimación de pose humana (17 keypoints)

Uso:
  source activate_ncs2.sh
  python demo_all.py                        # Ejecuta todos los demos
  python demo_all.py --model yolo           # Solo YOLOv8n
  python demo_all.py --model face           # Solo face detection
  python demo_all.py --model pose           # Solo pose estimation
  python demo_all.py --model classify       # Solo clasificación
  python demo_all.py --image foto.jpg       # Usar imagen personalizada
  python demo_all.py --device CPU           # Forzar CPU
  python demo_all.py --benchmark            # Benchmark extendido
"""

import sys
import time
import argparse
import numpy as np
import cv2
from pathlib import Path
from openvino.runtime import Core

SCRIPT_DIR = Path(__file__).parent
MODELS = {
    "classify": {
        "name": "SqueezeNet 1.1 (Clasificación)",
        "path": SCRIPT_DIR / "models" / "squeezenet1.1" / "squeezenet1.1.onnx",
        "labels": SCRIPT_DIR / "imagenet_classes.txt",
    },
    "yolo": {
        "name": "YOLOv8n (Detección de Objetos)",
        "path": SCRIPT_DIR / "models" / "yolov8n" / "yolov8n.onnx",
        "labels": SCRIPT_DIR / "coco_labels.txt",
    },
    "face": {
        "name": "Ultra-Light Face Detector",
        "path": SCRIPT_DIR / "models" / "face-detection" / "face-det-320.onnx",
    },
    "pose": {
        "name": "MoveNet Lightning (Pose Estimation)",
        "path": SCRIPT_DIR / "models" / "human-pose" / "movenet-lightning.onnx",
    },
}

POSE_KEYPOINTS = [
    "nariz", "ojo_izq", "ojo_der", "oreja_izq", "oreja_der",
    "hombro_izq", "hombro_der", "codo_izq", "codo_der",
    "muneca_izq", "muneca_der", "cadera_izq", "cadera_der",
    "rodilla_izq", "rodilla_der", "tobillo_izq", "tobillo_der",
]

POSE_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),  # cabeza
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # brazos
    (5, 11), (6, 12), (11, 12),  # torso
    (11, 13), (13, 15), (12, 14), (14, 16),  # piernas
]


def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def load_labels(path):
    with open(path) as f:
        return [l.strip() for l in f.readlines()]


def letterbox(img, new_shape=(640, 640)):
    """Redimensionar manteniendo aspect ratio con padding gris."""
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, r, (dw, dh)


def nms(boxes, scores, iou_threshold=0.45):
    """Non-Maximum Suppression simple."""
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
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
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


# ─────────── CLASIFICACIÓN ───────────
def run_classify(core, device, image_path, benchmark=False):
    print(f"\n{'─'*60}")
    print(f"  CLASIFICACIÓN - SqueezeNet 1.1")
    print(f"{'─'*60}")

    model = core.read_model(str(MODELS["classify"]["path"]))
    compiled = core.compile_model(model, device)
    input_layer = compiled.input(0)
    output_layer = compiled.output(0)

    img = cv2.imread(str(image_path))
    resized = cv2.resize(img, (224, 224))
    blob = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    mean = np.array([0.485, 0.456, 0.406]) * 255.0
    std = np.array([0.229, 0.224, 0.225]) * 255.0
    blob = (blob - mean) / std
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis].astype(np.float32)

    t0 = time.time()
    result = compiled([blob])
    t_infer = (time.time() - t0) * 1000

    output = softmax(result[output_layer].flatten())
    labels = load_labels(MODELS["classify"]["labels"])
    top5 = np.argsort(output)[-5:][::-1]

    print(f"\n  Imagen: {image_path}")
    print(f"  Inferencia: {t_infer:.1f}ms\n")
    for i, idx in enumerate(top5):
        label = labels[idx] if idx < len(labels) else f"class_{idx}"
        print(f"    {i+1}. {label:30s} {output[idx]*100:6.2f}%")

    if benchmark:
        _benchmark(compiled, blob, device)

    return compiled, blob


# ─────────── DETECCIÓN YOLOv8n ───────────
def run_yolo(core, device, image_path, benchmark=False):
    print(f"\n{'─'*60}")
    print(f"  DETECCIÓN DE OBJETOS - YOLOv8n")
    print(f"{'─'*60}")

    model = core.read_model(str(MODELS["yolo"]["path"]))
    compiled = core.compile_model(model, device)
    output_layer = compiled.output(0)

    img = cv2.imread(str(image_path))
    h_orig, w_orig = img.shape[:2]
    img_lb, ratio, (dw, dh) = letterbox(img, (640, 640))
    blob = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis]

    t0 = time.time()
    result = compiled([blob])
    t_infer = (time.time() - t0) * 1000

    # Output: [1, 84, 8400] -> transponer a [8400, 84]
    preds = result[output_layer][0].T  # [8400, 84]
    # Columnas 0-3: cx, cy, w, h; 4-83: class scores
    boxes_xywh = preds[:, :4]
    scores_all = preds[:, 4:]

    conf_threshold = 0.25
    class_ids = np.argmax(scores_all, axis=1)
    confidences = scores_all[np.arange(len(class_ids)), class_ids]
    mask = confidences > conf_threshold

    if mask.sum() > 0:
        boxes_xywh = boxes_xywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        # xywh -> xyxy
        boxes = np.zeros_like(boxes_xywh)
        boxes[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
        boxes[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
        boxes[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
        boxes[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

        # Deshacer letterbox
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - dw) / ratio
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - dh) / ratio

        keep = nms(boxes, confidences)
        labels = load_labels(MODELS["yolo"]["labels"])

        print(f"\n  Imagen: {image_path} ({w_orig}x{h_orig})")
        print(f"  Inferencia: {t_infer:.1f}ms")
        print(f"  Detecciones: {len(keep)}\n")
        for k in keep[:15]:
            cls = labels[class_ids[k]] if class_ids[k] < len(labels) else f"class_{class_ids[k]}"
            b = boxes[k].astype(int)
            print(f"    [{cls:15s}] conf={confidences[k]:.2f}  bbox=({b[0]},{b[1]})-({b[2]},{b[3]})")
    else:
        print(f"\n  Imagen: {image_path}")
        print(f"  Inferencia: {t_infer:.1f}ms")
        print(f"  No se detectaron objetos (threshold={conf_threshold})")

    if benchmark:
        _benchmark(compiled, blob, device)

    return compiled, blob


# ─────────── DETECCIÓN DE CARAS ───────────
def run_face(core, device, image_path, benchmark=False):
    print(f"\n{'─'*60}")
    print(f"  DETECCIÓN DE CARAS - Ultra-Light (1MB)")
    print(f"{'─'*60}")

    model = core.read_model(str(MODELS["face"]["path"]))
    compiled = core.compile_model(model, device)
    out_scores = compiled.output(0)
    out_boxes = compiled.output(1)

    img = cv2.imread(str(image_path))
    h_orig, w_orig = img.shape[:2]
    resized = cv2.resize(img, (320, 240))
    blob = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    blob = (blob - 127.0) / 128.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis]

    t0 = time.time()
    result = compiled([blob])
    t_infer = (time.time() - t0) * 1000

    scores = result[out_scores][0]  # [N, 2]
    boxes = result[out_boxes][0]    # [N, 4]

    face_scores = scores[:, 1]
    threshold = 0.7
    mask = face_scores > threshold

    print(f"\n  Imagen: {image_path} ({w_orig}x{h_orig})")
    print(f"  Inferencia: {t_infer:.1f}ms")

    if mask.sum() > 0:
        det_scores = face_scores[mask]
        det_boxes = boxes[mask]
        keep = nms(det_boxes, det_scores, 0.3)

        print(f"  Caras detectadas: {len(keep)}\n")
        for i, k in enumerate(keep[:10]):
            b = det_boxes[k]
            x1 = int(b[0] * w_orig)
            y1 = int(b[1] * h_orig)
            x2 = int(b[2] * w_orig)
            y2 = int(b[3] * h_orig)
            print(f"    Cara {i+1}: conf={det_scores[k]:.2f}  bbox=({x1},{y1})-({x2},{y2})")
    else:
        print(f"  No se detectaron caras (threshold={threshold})")

    if benchmark:
        _benchmark(compiled, blob, device)

    return compiled, blob


# ─────────── ESTIMACIÓN DE POSE ───────────
def run_pose(core, device, image_path, benchmark=False):
    print(f"\n{'─'*60}")
    print(f"  ESTIMACIÓN DE POSE - MoveNet Lightning")
    print(f"{'─'*60}")

    model = core.read_model(str(MODELS["pose"]["path"]))
    compiled = core.compile_model(model, device)
    output_layer = compiled.output(0)

    img = cv2.imread(str(image_path))
    h_orig, w_orig = img.shape[:2]
    resized = cv2.resize(img, (192, 192))
    blob = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.int32)
    blob = blob[np.newaxis]  # NHWC [1, 192, 192, 3]

    t0 = time.time()
    result = compiled([blob])
    t_infer = (time.time() - t0) * 1000

    keypoints = result[output_layer][0, 0]  # [17, 3] -> y, x, confidence

    print(f"\n  Imagen: {image_path} ({w_orig}x{h_orig})")
    print(f"  Inferencia: {t_infer:.1f}ms")
    print(f"  Keypoints detectados:\n")

    detected = 0
    for i, kp in enumerate(keypoints):
        y, x, conf = kp
        if conf > 0.2:
            detected += 1
            px = int(x * w_orig)
            py = int(y * h_orig)
            print(f"    {POSE_KEYPOINTS[i]:15s}  conf={conf:.2f}  pos=({px:4d},{py:4d})")

    print(f"\n  Total keypoints válidos: {detected}/17")

    if benchmark:
        _benchmark(compiled, blob, device)

    return compiled, blob


# ─────────── BENCHMARK ───────────
def _benchmark(compiled, blob, device, n_warmup=5, n_iter=50):
    print(f"\n  Benchmark ({n_iter} iteraciones en {device}):")

    # Warmup
    for _ in range(n_warmup):
        compiled([blob])

    times = []
    for _ in range(n_iter):
        t0 = time.time()
        compiled([blob])
        times.append((time.time() - t0) * 1000)

    times = np.array(times)
    print(f"    Media:  {times.mean():.1f}ms")
    print(f"    Min:    {times.min():.1f}ms")
    print(f"    Max:    {times.max():.1f}ms")
    print(f"    Std:    {times.std():.1f}ms")
    print(f"    FPS:    {1000/times.mean():.1f}")


def run_comparison(core, image_path):
    """Comparativa CPU vs NCS2 para todos los modelos."""
    print(f"\n{'='*60}")
    print(f"  COMPARATIVA CPU vs NCS2")
    print(f"{'='*60}")

    n_iter = 20
    results = {}

    for model_key, model_info in MODELS.items():
        if not model_info["path"].exists():
            continue
        model = core.read_model(str(model_info["path"]))

        # Preparar input según modelo
        img = cv2.imread(str(image_path))
        if model_key == "classify":
            r = cv2.resize(img, (224, 224))
            b = cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32)
            b = (b - np.array([0.485,0.456,0.406])*255) / (np.array([0.229,0.224,0.225])*255)
            blob = np.transpose(b, (2,0,1))[np.newaxis].astype(np.float32)
        elif model_key == "yolo":
            img_lb, _, _ = letterbox(img, (640, 640))
            b = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            blob = np.transpose(b, (2,0,1))[np.newaxis]
        elif model_key == "face":
            r = cv2.resize(img, (320, 240))
            b = cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32)
            blob = np.transpose((b - 127) / 128, (2,0,1))[np.newaxis]
        elif model_key == "pose":
            r = cv2.resize(img, (192, 192))
            blob = cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.int32)[np.newaxis]

        for dev in ["CPU", "MYRIAD"]:
            if dev not in core.available_devices:
                continue
            try:
                compiled = core.compile_model(model, dev)
                # Warmup
                for _ in range(3):
                    compiled([blob])
                times = []
                for _ in range(n_iter):
                    t0 = time.time()
                    compiled([blob])
                    times.append((time.time() - t0) * 1000)
                avg = np.mean(times)
                results[(model_key, dev)] = avg
            except RuntimeError as e:
                print(f"\n    ({dev} no soporta este modelo: {str(e)[:60]}...)")

        print(f"\n  {model_info['name']}:")
        cpu_t = results.get((model_key, "CPU"), 0)
        ncs_t = results.get((model_key, "MYRIAD"), 0)
        if cpu_t > 0:
            print(f"    CPU:   {cpu_t:7.1f}ms  ({1000/cpu_t:5.1f} FPS)")
        if ncs_t > 0:
            print(f"    NCS2:  {ncs_t:7.1f}ms  ({1000/ncs_t:5.1f} FPS)")
        if cpu_t > 0 and ncs_t > 0:
            print(f"    Speedup: {cpu_t/ncs_t:.1f}x")


def main():
    parser = argparse.ArgumentParser(description="Demo Intel NCS2 - Múltiples modelos")
    parser.add_argument("--model", choices=["classify", "yolo", "face", "pose", "all"],
                        default="all", help="Modelo a ejecutar")
    parser.add_argument("--image", default=str(SCRIPT_DIR / "test_dog.jpg"),
                        help="Imagen de entrada")
    parser.add_argument("--device", default="MYRIAD", choices=["CPU", "MYRIAD"],
                        help="Dispositivo de inferencia")
    parser.add_argument("--benchmark", action="store_true",
                        help="Ejecutar benchmark extendido")
    parser.add_argument("--compare", action="store_true",
                        help="Comparativa CPU vs NCS2")
    args = parser.parse_args()

    print(f"{'='*60}")
    print(f"  Intel NCS2 Demo Suite")
    print(f"  Movidius Myriad X VPU")
    print(f"{'='*60}")

    core = Core()
    print(f"\n  Dispositivos: {core.available_devices}")
    print(f"  Target: {args.device}")
    print(f"  Imagen: {args.image}")

    if args.device not in core.available_devices:
        print(f"\n  ERROR: '{args.device}' no disponible")
        sys.exit(1)

    if not Path(args.image).exists():
        print(f"\n  ERROR: Imagen '{args.image}' no encontrada")
        sys.exit(1)

    runners = {
        "classify": run_classify,
        "yolo": run_yolo,
        "face": run_face,
        "pose": run_pose,
    }

    if args.compare:
        run_comparison(core, args.image)
    elif args.model == "all":
        for key, runner in runners.items():
            if MODELS[key]["path"].exists():
                runner(core, args.device, args.image, args.benchmark)
            else:
                print(f"\n  SKIP: {MODELS[key]['name']} (modelo no encontrado)")
    else:
        runners[args.model](core, args.device, args.image, args.benchmark)

    print(f"\n{'='*60}")
    print(f"  Demo completado")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
