# src/train_yolo.py
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import sys
import json

try:
    from ultralytics import YOLO
except ImportError:
    print("ERROR: No se encontró 'ultralytics'. Instala con: pip install ultralytics")
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Entrenamiento YOLOv8 para detección de casas (house)"
    )
    p.add_argument("--data", type=str, default="data.yaml",
                   help="Ruta al YAML del dataset (por defecto: data.yaml)")
    p.add_argument("--model", type=str, default="yolov8n.pt",
                   help="Modelo base: yolov8n.pt | yolov8s.pt | yolov8m.pt | etc.")
    p.add_argument("--epochs", type=int, default=50, help="Épocas de entrenamiento")
    p.add_argument("--imgsz", type=int, default=640, help="Tamaño de imagen")
    p.add_argument("--batch", type=str, default="AUTO",
                   help="Tamaño de batch (num o 'AUTO')")
    p.add_argument("--device", type=str, default="0",
                   help="GPU id (e.g. '0') o 'cpu'")
    p.add_argument("--workers", type=int, default=8, help="Num. workers dataloader")
    p.add_argument("--project", type=str, default="runs/train", help="Carpeta proyecto")
    p.add_argument("--name", type=str, default="houses", help="Nombre del experimento")
    p.add_argument("--seed", type=int, default=42, help="Seed")
    p.add_argument("--patience", type=int, default=20,
                   help="Early stop patience (épocas sin mejora)")
    p.add_argument("--save_best", action="store_true",
                   help="(Opcional) Forzar guardar también last a models/")
    return p.parse_args()


def main():
    args = parse_args()

    # --- Rutas importantes ---
    repo_root = Path.cwd()  # Ejecutar desde la raíz del proyecto
    data_path = (repo_root / args.data).resolve()
    models_dir = (repo_root / "models")
    models_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        print(f"ERROR: No se encontró el YAML de datos en: {data_path}")
        sys.exit(1)

    print("===== CONFIGURACIÓN =====")
    print(json.dumps({
        "data": str(data_path),
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "project": args.project,
        "name": args.name,
        "seed": args.seed,
        "patience": args.patience
    }, indent=2))

    # --- Cargar modelo base (transfer learning) ---
    model = YOLO(args.model)

    # --- Entrenamiento ---
    print("\n>>> Iniciando entrenamiento...")
    train_results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        seed=args.seed,
        patience=args.patience,
        verbose=True
    )

    # Ubicación del experimento (Ultralytics guarda 'weights/best.pt' y 'weights/last.pt')
    save_dir: Path = Path(train_results.save_dir)  # type: ignore[attr-defined]
    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"

    if not best_weights.exists():
        print("ADVERTENCIA: No se encontró best.pt. Revisa el entrenamiento.")
    else:
        # Copiar los mejores pesos a models/house-yolo.pt
        target_best = models_dir / "house-yolo.pt"
        shutil.copy2(best_weights, target_best)
        print(f"\n✅ Mejores pesos copiados a: {target_best}")

    if args.save_best and last_weights.exists():
        target_last = models_dir / "house-yolo-last.pt"
        shutil.copy2(last_weights, target_last)
        print(f"ℹ️  Pesos 'last.pt' copiados a: {target_last}")

    # --- Validación posterior (en conjunto de val definido en data.yaml) ---
    print("\n>>> Validando el modelo (métricas en conjunto de validación)...")
    metrics = model.val(
        data=str(data_path),
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        split="val"  # asegura que use el split de validación del YAML
    )

    # Ultralytics expone métricas útiles en metrics.box
    try:
        # mAPs
        map50_95 = float(metrics.box.map)          # mAP@0.5:0.95
        map50 = float(metrics.box.map50)           # mAP@0.5
        # Precisión/Recall promedio (aprox)
        precision = float(metrics.box.mp)          # mean precision
        recall = float(metrics.box.mr)             # mean recall

        print("\n===== MÉTRICAS (VAL) =====")
        print(f"mAP@0.5:0.95 : {map50_95:.4f}")
        print(f"mAP@0.5     : {map50:.4f}")
        print(f"Precision   : {precision:.4f}")
        print(f"Recall      : {recall:.4f}")

        # Guardar métricas resumidas en JSON
        summary = {
            "mAP50-95": map50_95,
            "mAP50": map50,
            "precision": precision,
            "recall": recall,
            "weights_used": str(best_weights if best_weights.exists() else last_weights),
            "runs_dir": str(save_dir)
        }
        metrics_path = save_dir / "metrics_summary.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\n📝 Resumen de métricas guardado en: {metrics_path}")

    except Exception as e:
        print(f"ADVERTENCIA: No se pudieron leer métricas detalladas ({e}). "
              f"Revisa los archivos en {save_dir}")

    print("\n🎉 Entrenamiento y validación finalizados.")


if __name__ == "__main__":
    main()
