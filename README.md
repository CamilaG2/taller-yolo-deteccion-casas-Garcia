# 🏠 Taller Técnico: Detección de Casas en Imágenes Colombianas usando YOLOv8

Proyecto desarrollado para el curso **Visión Computacional – Universidad del Rosario (2025)**.  
El objetivo es construir un detector de **casas (class: house)** a partir de imágenes colombianas, entrenar un modelo YOLOv8 y desplegar un servicio de inferencia local mediante una API REST.

## 📂 Estructura del Proyecto
```
taller-yolo-casas/
├── dataset/
│ ├── images/
│ │ ├── train/
│ │ └── val/
│ ├── labels/
│ │ ├── train/
│ │ └── val/
├── models/
│ └── house-yolo.pt
├── src/
│ ├── train_yolo.py
│ ├── inferencia.py
│ └── utils.py
├── data.yaml
├── requirements.txt
└── README.md
```

## 🎯 Objetivo General
Entrenar un modelo YOLOv8 capaz de **detectar casas** en imágenes colombianas urbanas o rurales y generar un flujo completo de entrenamiento, validación e inferencia.

## 1. Preparación del Dataset

1. Recolectar al menos **40 imágenes** colombianas (variando tipo de vivienda, iluminación y entorno).
2. Anotar las casas visibles con **bounding boxes** usando Roboflow o LabelImg.
3. Exportar en formato YOLOv8 y organizar el dataset:
```
dataset/
├── images/train/
├── images/val/
├── labels/train/
└── labels/val/
```
---
4. Crear el archivo `data.yaml` en la raíz:
```
train: dataset/images/train
val: dataset/images/val
nc: 1
names: ['house']
```

## 2. Instalación
```
# (opcional) Crear y activar entorno virtual
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# Instalar dependencias
pip install -r requirements.txt

# Verificar instalación de YOLO
yolo version
```

## 3. Entrenamiento del modelo
Ejecuta desde la raíz (donde está data.yaml):
```
python src/train_yolo.py --data data.yaml --model yolov8n.pt --epochs 50 --imgsz 640 --device 0
# si no tienes GPU:
# python src/train_yolo.py --data data.yaml --model yolov8n.pt --epochs 50 --imgsz 640 --device cpu
```

## 4. API
Levanta el servidor:
```
python src/inferencia.py --api
# o apuntando a pesos específicos:
# python src/inferencia.py --api --weights models/house-yolo.pt
```
