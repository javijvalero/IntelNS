#!/usr/bin/env python3
"""
Demo de clasificación de imágenes con Intel NCS2 (Movidius Myriad X)
Usa SqueezeNet 1.1 (ONNX) ejecutado en el NCS2 via OpenVINO.

Uso:
  source activate_ncs2.sh
  python demo_classify.py [imagen] [--device CPU|MYRIAD]
"""

import sys
import time
import numpy as np
from pathlib import Path
from openvino.runtime import Core

SCRIPT_DIR = Path(__file__).parent
MODEL_PATH = SCRIPT_DIR / "models" / "squeezenet1.1" / "squeezenet1.1.onnx"
LABELS_PATH = SCRIPT_DIR / "imagenet_classes.txt"
DEFAULT_IMAGE = SCRIPT_DIR / "test_dog.jpg"


def load_labels(path):
    with open(path, "r") as f:
        return [line.strip() for line in f.readlines()]


def preprocess_image(image_path, input_shape):
    """Preprocesa imagen para SqueezeNet: resize, normalizar, NCHW."""
    import cv2
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {image_path}")

    # SqueezeNet espera 224x224
    h, w = input_shape[2], input_shape[3]
    img = cv2.resize(img, (w, h))

    # BGR -> RGB, normalizar (ImageNet mean/std)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    mean = np.array([0.485, 0.456, 0.406]) * 255.0
    std = np.array([0.229, 0.224, 0.225]) * 255.0
    img = (img - mean) / std

    # HWC -> NCHW
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0).astype(np.float32)
    return img


def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_IMAGE)
    device = "MYRIAD"
    if "--device" in sys.argv:
        idx = sys.argv.index("--device")
        device = sys.argv[idx + 1]

    print(f"{'='*60}")
    print(f"  Demo Intel NCS2 - Clasificación de Imágenes")
    print(f"{'='*60}")

    # Inicializar OpenVINO
    core = Core()
    print(f"\nDispositivos disponibles: {core.available_devices}")
    print(f"Dispositivo seleccionado: {device}")

    if device not in core.available_devices:
        print(f"\nERROR: Dispositivo '{device}' no disponible.")
        print(f"Dispositivos detectados: {core.available_devices}")
        sys.exit(1)

    # Cargar modelo
    print(f"\nCargando modelo: {MODEL_PATH.name}")
    t0 = time.time()
    model = core.read_model(str(MODEL_PATH))

    # Compilar para el dispositivo
    compiled = core.compile_model(model, device)
    t_load = time.time() - t0
    print(f"Modelo compilado en {t_load:.2f}s")

    # Info del modelo
    input_layer = compiled.input(0)
    output_layer = compiled.output(0)
    input_shape = input_layer.shape
    print(f"Input: {input_layer.any_name} shape={input_shape}")
    print(f"Output: {output_layer.any_name} shape={output_layer.shape}")

    # Preprocesar imagen
    print(f"\nImagen: {image_path}")
    img = preprocess_image(image_path, input_shape)

    # Inferencia
    print(f"\nEjecutando inferencia en {device}...")
    t0 = time.time()
    result = compiled([img])
    t_infer = time.time() - t0

    # Procesar resultados
    output = result[output_layer].flatten()
    probs = softmax(output)

    # Top 5
    labels = load_labels(LABELS_PATH)
    top5_idx = np.argsort(probs)[-5:][::-1]

    print(f"\nResultados (inferencia: {t_infer*1000:.1f}ms):")
    print(f"{'-'*45}")
    for i, idx in enumerate(top5_idx):
        label = labels[idx] if idx < len(labels) else f"class_{idx}"
        print(f"  {i+1}. {label:30s} {probs[idx]*100:6.2f}%")
    print(f"{'-'*45}")

    # Benchmark: 10 inferencias
    print(f"\nBenchmark: 10 inferencias consecutivas...")
    times = []
    for _ in range(10):
        t0 = time.time()
        compiled([img])
        times.append(time.time() - t0)
    avg = np.mean(times) * 1000
    fps = 1000.0 / avg
    print(f"  Media: {avg:.1f}ms | FPS: {fps:.1f}")

    # Comparar CPU vs MYRIAD si es posible
    if device == "MYRIAD" and "CPU" in core.available_devices:
        print(f"\nComparando con CPU...")
        compiled_cpu = core.compile_model(model, "CPU")
        times_cpu = []
        for _ in range(10):
            t0 = time.time()
            compiled_cpu([img])
            times_cpu.append(time.time() - t0)
        avg_cpu = np.mean(times_cpu) * 1000
        fps_cpu = 1000.0 / avg_cpu
        print(f"  CPU  - Media: {avg_cpu:.1f}ms | FPS: {fps_cpu:.1f}")
        print(f"  NCS2 - Media: {avg:.1f}ms | FPS: {fps:.1f}")
        speedup = avg_cpu / avg
        print(f"  Speedup NCS2 vs CPU: {speedup:.2f}x")

    print(f"\n{'='*60}")


if __name__ == "__main__":
    main()
