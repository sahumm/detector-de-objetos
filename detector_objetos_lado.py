"""
==============================================================================
 VIBREYES - Sistema de Visión por Computadora para Personas con Discapacidad Visual
 Script: Detección en Tiempo Real con YOLO + Estimación de Distancia
 Autor: Proyecto Vibreyes
==============================================================================

INSTALACIÓN RÁPIDA:
    pip install ultralytics opencv-python numpy

USO:
    python vibreyes_detector.py

ZONAS:
    IZQUIERDA / DERECHA — divididas por línea vertical central
    Si un objeto cruza la línea central → se detecta en AMBOS lados
    CERCA  → objeto a menos de 50cm  (zona roja)
    MEDIO  → objeto entre 50–100cm   (zona naranja)
    LEJOS  → objeto entre 100–150cm  (zona verde)
==============================================================================
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time

# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

MODEL_PATH   = "yolov8n.pt"
CAMERA_INDEX = 0
FRAME_WIDTH  = 640
FRAME_HEIGHT = 480
CONFIDENCE_THRESHOLD = 0.4
TARGET_CLASSES = None

THRESHOLD_CERCA = 0.20   # >20% del frame → CERCA  (<50cm)
THRESHOLD_MEDIO = 0.06   # >6%  del frame → MEDIO  (50–100cm)
                          # <6%  del frame → LEJOS  (100–150cm)

TARGET_FPS      = 15
SHOW_DEBUG_INFO = True
WINDOW_NAME     = "Vibreyes — Detección de Obstáculos"

# ==============================================================================
# MAPEO DE DISTANCIA
# ==============================================================================

DISTANCE_MAP = {
    "cerca": {"label": "CERCA", "color": (0, 0, 220),    "intensity": 3},
    "medio": {"label": "MEDIO", "color": (0, 140, 255),   "intensity": 2},
    "lejos": {"label": "LEJOS", "color": (0, 200, 60),    "intensity": 1},
    "libre": {"label": "LIBRE", "color": (180, 180, 180), "intensity": 0},
}

PRIORITY_ORDER = ["cerca", "medio", "lejos", "libre"]

PRIORITY_CLASSES = {
    0:  "persona",
    9:  "semáforo",
    11: "señal de stop",
    2:  "coche",
    3:  "moto",
    5:  "autobús",
    7:  "camión",
}

# ==============================================================================
# FUNCIÓN: Estimar distancia por área del bounding box
# ==============================================================================

def estimate_distance(box_w, box_h, frame_w, frame_h):
    relative_area = (box_w * box_h) / (frame_w * frame_h)

    if relative_area >= THRESHOLD_CERCA:
        return "cerca", relative_area
    elif relative_area >= THRESHOLD_MEDIO:
        return "medio", relative_area
    else:
        return "lejos", relative_area


# ==============================================================================
# FUNCIÓN: Determinar en qué lado(s) está el objeto
# Retorna lista con 'izq', 'der', o ambos si cruza la línea central
# ==============================================================================

def get_sides(x1, x2, frame_w):
    mid_x = frame_w // 2
    sides = []
    if x1 < mid_x:   # el box empieza antes de la mitad → toca izquierda
        sides.append("izq")
    if x2 > mid_x:   # el box termina después de la mitad → toca derecha
        sides.append("der")
    return sides


# ==============================================================================
# FUNCIÓN: Señal háptica (simulada)
# ==============================================================================

def send_vibration_signal(intensity_izq, intensity_der):
    if intensity_izq > 0 or intensity_der > 0:
        timestamp = time.strftime("%H:%M:%S")
        print(f"[{timestamp}] IZQ: {intensity_izq} | DER: {intensity_der}")


# ==============================================================================
# FUNCIÓN: Dibujar UI
# ==============================================================================

def draw_vibreyes_ui(frame, detections, fps, frame_w, frame_h, show_debug=True):

    mid_x = frame_w // 2

    # ── Línea divisoria vertical central ──────────────────────────────────
    cv2.line(frame, (mid_x, 0), (mid_x, frame_h), (255, 255, 255), 1)

    # ── Estado más peligroso por lado ─────────────────────────────────────
    best_izq = "libre"
    best_der = "libre"

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        distance_zone  = det["distance_zone"]
        sides          = det["sides"]

        zone_info = DISTANCE_MAP[distance_zone]
        color     = zone_info["color"]
        thickness = 3 if det["is_priority"] else 2

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Etiqueta encima del box
        label_text = f"{det['label']} {det['confidence']:.0%}"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label_text, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        # Zona debajo del box
        cv2.putText(frame, zone_info["label"], (x1 + 3, y2 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Indicador de lados activos
        sides_text = "+".join(sides).upper()
        cv2.putText(frame, sides_text, (x1 + 3, y2 + 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        if show_debug:
            cv2.putText(frame, f"area:{det['relative_area']:.2%}", (x1 + 3, y2 + 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)

        # Actualizar mejor estado por lado
        idx = PRIORITY_ORDER.index(distance_zone)
        if "izq" in sides and idx < PRIORITY_ORDER.index(best_izq):
            best_izq = distance_zone
        if "der" in sides and idx < PRIORITY_ORDER.index(best_der):
            best_der = distance_zone

    # ── Panel inferior: estado izquierda / derecha ─────────────────────────
    panel_y = frame_h - 50
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, panel_y), (frame_w, frame_h), (20, 20, 20), -1)
    frame[panel_y:] = cv2.addWeighted(overlay[panel_y:], 0.80, frame[panel_y:], 0.20, 0)

    izq_info = DISTANCE_MAP[best_izq]
    der_info = DISTANCE_MAP[best_der]

    cv2.putText(frame, f"IZQ: {izq_info['label']}", (10, frame_h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, izq_info["color"], 2)

    cv2.line(frame, (mid_x, panel_y), (mid_x, frame_h), (255, 255, 255), 1)

    cv2.putText(frame, f"DER: {der_info['label']}", (mid_x + 10, frame_h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, der_info["color"], 2)

    # ── Panel superior: nombre + FPS ───────────────────────────────────────
    panel_h = 40
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, 0), (frame_w, panel_h), (20, 20, 20), -1)
    frame[:panel_h] = cv2.addWeighted(overlay2[:panel_h], 0.75, frame[:panel_h], 0.25, 0)

    cv2.putText(frame, "VIBREYES", (10, 28),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 200, 255), 2)

    if show_debug:
        cv2.putText(frame, f"FPS: {fps:.1f}", (frame_w - 110, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

    return frame, best_izq, best_der


# ==============================================================================
# FUNCIÓN PRINCIPAL
# ==============================================================================

def main():
    print("=" * 60)
    print("  VIBREYES — Detección con zonas Izquierda / Derecha")
    print("=" * 60)
    print(f"  Modelo:      {MODEL_PATH}")
    print(f"  Cámara:      índice {CAMERA_INDEX}")
    print(f"  Resolución:  {FRAME_WIDTH}x{FRAME_HEIGHT}")
    print(f"  Confianza:   {CONFIDENCE_THRESHOLD:.0%}")
    print(f"  FPS objetivo:{TARGET_FPS}")
    print("=" * 60)
    print("  Controles:")
    print("    Q / ESC → Salir")
    print("    D       → Toggle debug info")
    print("    +/-     → Ajustar umbral de confianza")
    print("=" * 60)

    print(f"\n[INFO] Cargando modelo '{MODEL_PATH}'...")
    try:
        model = YOLO(MODEL_PATH)
        print("[INFO] Modelo cargado correctamente.")
    except Exception as e:
        print(f"[ERROR] No se pudo cargar el modelo: {e}")
        return

    print(f"\n[INFO] Abriendo cámara {CAMERA_INDEX}...")
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("[WARN] V4L2 falló, intentando backend por defecto...")
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir la cámara {CAMERA_INDEX}.")
        print("[HINT] Corre: v4l2-ctl --list-devices")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Resolución efectiva: {frame_w}x{frame_h}")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, frame_w, frame_h)

    confidence_threshold = CONFIDENCE_THRESHOLD
    show_debug  = SHOW_DEBUG_INFO
    frame_count = 0
    fps         = 0.0
    fps_timer   = time.time()
    frame_delay = 1.0 / TARGET_FPS

    print("\n[INFO] Iniciando detección en tiempo real...\n")

    while True:
        loop_start = time.time()

        ret, frame = cap.read()
        if not ret:
            print("[WARN] No se pudo leer frame. Reintentando...")
            time.sleep(0.1)
            continue

        results = model(
            frame,
            conf=confidence_threshold,
            classes=TARGET_CLASSES,
            verbose=False,
            imgsz=FRAME_WIDTH,
        )

        detections = []

        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf     = float(box.conf[0])
                class_id = int(box.cls[0])

                class_name = model.names.get(class_id, f"clase_{class_id}")
                if class_id in PRIORITY_CLASSES:
                    class_name = PRIORITY_CLASSES[class_id]

                bw = x2 - x1
                bh = y2 - y1
                distance_zone, relative_area = estimate_distance(bw, bh, frame_w, frame_h)

                # ── FIX: lista de lados según si el box cruza la línea ─────
                sides = get_sides(x1, x2, frame_w)

                detections.append({
                    "box":           (x1, y1, x2, y2),
                    "label":         class_name,
                    "confidence":    conf,
                    "class_id":      class_id,
                    "distance_zone": distance_zone,
                    "relative_area": relative_area,
                    "is_priority":   class_id in PRIORITY_CLASSES,
                    "sides":         sides,
                })

        detections.sort(key=lambda d: d["relative_area"], reverse=True)

        frame_count += 1
        if frame_count % 10 == 0:
            now = time.time()
            fps = 10 / (now - fps_timer)
            fps_timer = now

        frame, best_izq, best_der = draw_vibreyes_ui(
            frame, detections, fps, frame_w, frame_h, show_debug
        )

        send_vibration_signal(
            DISTANCE_MAP[best_izq]["intensity"],
            DISTANCE_MAP[best_der]["intensity"]
        )

        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in [ord('q'), 27]:
            print("\n[INFO] Saliendo...")
            break
        elif key == ord('d'):
            show_debug = not show_debug
            print(f"[INFO] Debug: {'ON' if show_debug else 'OFF'}")
        elif key == ord('+'):
            confidence_threshold = min(0.95, confidence_threshold + 0.05)
            print(f"[INFO] Confianza: {confidence_threshold:.0%}")
        elif key == ord('-'):
            confidence_threshold = max(0.05, confidence_threshold - 0.05)
            print(f"[INFO] Confianza: {confidence_threshold:.0%}")

        elapsed    = time.time() - loop_start
        sleep_time = frame_delay - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Vibreyes terminado correctamente.")


if __name__ == "__main__":
    main()