# src/inferencia.py
from __future__ import annotations
import argparse
import io
import os
from pathlib import Path
from typing import List, Dict, Any

from ultralytics import YOLO
from PIL import Image

# --- FastAPI ---
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

# ==========================================================
# ========   INFERENCIA DESDE CONSOLA (CLI)   ==============
# ==========================================================
def load_model(weights_path: str) -> YOLO:
    wp = Path(weights_path)
    if not wp.exists():
        raise FileNotFoundError(f"No se encontró el archivo de pesos: {wp.resolve()}")
    model = YOLO(str(wp))
    # Normalizar nombre de clase a 'house'
    try:
        model.names = {int(k): "house" for k in (model.names or {0: "house"})}
    except Exception:
        pass
    return model


def predict_image(
    image_path: str,
    weights_path: str = "models/house-yolo.pt",
    conf: float = 0.25,
    iou: float = 0.45,
    device: str = "cpu",
    save: bool = True,
    show: bool = True,
) -> None:
    model = load_model(weights_path)
    img = Path(image_path)
    if not img.exists():
        raise FileNotFoundError(f"No se encontró la imagen: {img.resolve()}")

    results = model.predict(
        source=str(img),
        conf=conf,
        iou=iou,
        device=device,
        save=save,
        show=show,
        project="runs/detect",
        name="manual",
        verbose=True,
    )

    # Mostrar en formato requerido
    r = results[0]
    detections = []
    if r.boxes is not None and len(r.boxes) > 0:
        for b in r.boxes:
            score = float(b.conf)
            x1, y1, x2, y2 = map(float, b.xyxy.tolist()[0])
            detections.append({"class": "house", "score": score, "bbox": [x1, y1, x2, y2]})

    print("\n=== Detecciones (JSON) ===")
    print(detections if detections else "[]")


# ==========================================================
# ===============   API DE INFERENCIA   ====================
# ==========================================================
app = FastAPI(title="API de Inferencia YOLO - Detección de Casas")

# Se puede sobrescribir por variable de entorno YOLO_WEIGHTS
MODEL_PATH = os.getenv("YOLO_WEIGHTS", "models/house-yolo.pt")
API_MODEL: YOLO | None = None
API_DEVICE = os.getenv("YOLO_DEVICE", "cpu")  # por defecto CPU en servidor


@app.on_event("startup")
def _startup() -> None:
    """
    Carga perezosa del modelo al iniciar la app, con logs claros.
    """
    global API_MODEL
    wp = Path(MODEL_PATH).resolve()
    print(f"[startup] Intentando cargar pesos desde: {wp}")
    print(f"[startup] Existe el archivo? {wp.exists()}")

    if not wp.exists():
        # No abortamos el proceso; dejamos el detalle para los endpoints
        API_MODEL = None
        print(f"[startup][ERROR] No se encontró el archivo de pesos: {wp}")
        return

    try:
        model = YOLO(str(wp))
        # forzar la única clase a 'house'
        try:
            model.names = {int(k): "house" for k in (model.names or {0: "house"})}
        except Exception:
            pass
        API_MODEL = model
        print(f"[startup] Modelo cargado OK: {wp.name}")
        print(f"[startup] Clases: {API_MODEL.names}")
    except Exception as e:
        API_MODEL = None
        print(f"[startup][ERROR] Falló la carga del modelo: {e}")


@app.get("/")
def root() -> Dict[str, Any]:
    """
    Healthcheck con pistas de diagnóstico.
    """
    wp = Path(MODEL_PATH).resolve()
    return {
        "status": "ok" if API_MODEL is not None else "error",
        "weights_expected": str(wp),
        "weights_exists": wp.exists(),
        "device": API_DEVICE,
        "message": ("Modelo cargado" if API_MODEL is not None else "Modelo no cargado; revisa ruta/archivo"),
    }


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """
    Devuelve SOLO el arreglo de detecciones:
    [
      {"class": "house", "score": 0.92, "bbox": [x1,y1,x2,y2]},
      ...
    ]
    """
    if API_MODEL is None:
        wp = Path(MODEL_PATH).resolve()
        raise HTTPException(
            status_code=500,
            detail=f"Modelo no cargado. Revisa que existan los pesos en: {wp}",
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # Inferencia (forzamos CPU por defecto para estabilidad en server)
        results = API_MODEL.predict(
            source=image,
            conf=0.25,
            iou=0.45,
            device=API_DEVICE,
            save=False,
            verbose=False,
        )
        r = results[0]

        detections: List[Dict[str, Any]] = []
        if r.boxes is not None and len(r.boxes) > 0:
            for box in r.boxes:
                score = float(box.conf)
                x1, y1, x2, y2 = map(float, box.xyxy.tolist()[0])
                detections.append({"class": "house", "score": score, "bbox": [x1, y1, x2, y2]})

        return JSONResponse(content=detections)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error procesando la imagen: {e}")


# ==========================================================
# =============   EJECUCIÓN DESDE TERMINAL   ================
# ==========================================================
def parse_args():
    p = argparse.ArgumentParser(description="Inferencia YOLOv8 - Detección de Casas")
    p.add_argument("--image", type=str, help="Ruta a imagen (ej: test.jpg)")
    p.add_argument("--weights", type=str, default="models/house-yolo.pt", help="Ruta a los pesos")
    p.add_argument("--conf", type=float, default=0.25, help="Umbral de confianza (0-1)")
    p.add_argument("--iou", type=float, default=0.45, help="Umbral IOU (0-1)")
    p.add_argument("--device", type=str, default="cpu", help="GPU id o 'cpu'")
    p.add_argument("--no-save", action="store_true", help="No guardar imagen con resultados")
    p.add_argument("--no-show", action="store_true", help="No mostrar ventana")
    p.add_argument("--api", action="store_true", help="Levantar la API en modo servidor")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.api:
        # Si pasas --weights para la API, lo propagamos por variable de entorno,
        # de modo que el startup lo use.
        os.environ["YOLO_WEIGHTS"] = args.weights
        # También puedes forzar GPU: os.environ["YOLO_DEVICE"] = "0"
        print("🚀 Iniciando API en http://127.0.0.1:8000")
        uvicorn.run("inferencia:app", host="0.0.0.0", port=8000, reload=True)
    elif args.image:
        predict_image(
            image_path=args.image,
            weights_path=args.weights,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            save=not args.no_save,
            show=not args.no_show,
        )
    else:
        print("❗ Debes especificar una imagen con --image o usar --api para modo servidor.")
