# Propuesta Técnica de Arquitecturas CNN y Estructura del Módulo (Entrega 2)
**Responsable:** Brandon (Responsable de Redes Neuronales Convolucionales)
**Proyecto:** WildGuard - Dron de Conservación para Identificar Fauna Silvestre
**Fecha:** 11 de Noviembre de 2026

---

## 1. Estructura de Directorios Propuesta para CNN

```text
WildGuard-Fauna/
├── processed_data/              # Generados en E1 (train_split.csv, val_split.csv, test_split.csv)
├── models/                      # Modelos exportados (.keras) e historiales de entrenamiento
├── resultados/                  # Curvas, matrices de confusión, Grad-CAM y tablas (.png / .csv)
└── WildGuard-Fauna.ipynb        # Notebook ejecutable principal
```