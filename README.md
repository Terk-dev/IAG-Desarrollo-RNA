# 🏠 Housing Price Prediction — Neural Network with Keras

Práctica de **deep learning aplicado a regresión** sobre el dataset público [Housing Prices Dataset (Kaggle)](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset).

Implementa un pipeline completo: exploración → preprocesamiento → arquitectura de red neuronal densa → entrenamiento con regularización → evaluación y comparación con baseline.

---

## 📋 Descripción del caso

Una firma de inversión inmobiliaria necesita estimar el precio de venta de propiedades a partir de sus características físicas. El objetivo es construir un modelo más preciso que la regresión lineal tradicional, con criterios de negocio definidos:

- **R²** superior a 0.60
- **RMSE** inferior al 15% del precio promedio

---

## 📂 Estructura del proyecto

```
├── rna_practica_housing.ipynb   # Notebook principal (pipeline completo)
├── Housing.csv                  # Dataset (545 viviendas, 13 columnas)
├── modelo_housing.keras         # Modelo serializado (generado al ejecutar)
├── scaler_housing.pkl           # StandardScaler ajustado a train (generado al ejecutar)
├── metadata_housing.pkl         # y_mean, y_std, feature_names (generado al ejecutar)
└── README.md
```

---

## 🗂️ Dataset

545 registros con las siguientes variables:

| Variable | Tipo | Descripción |
|---|---|---|
| `price` | Continua | **Target** — precio de venta |
| `area` | Continua | Superficie en pies² |
| `bedrooms` | Discreta | Nº de habitaciones |
| `bathrooms` | Discreta | Nº de baños |
| `stories` | Discreta | Nº de pisos |
| `mainroad` | Binaria | Acceso a calle principal |
| `guestroom` | Binaria | Habitación de invitados |
| `basement` | Binaria | Sótano |
| `hotwaterheating` | Binaria | Calefacción de agua caliente |
| `airconditioning` | Binaria | Aire acondicionado |
| `parking` | Discreta | Plazas de garaje |
| `prefarea` | Binaria | Zona preferencial |
| `furnishingstatus` | Categórica | furnished / semi-furnished / unfurnished |

---

## 🧠 Lo que se aprende con esta práctica

### 1. Pipeline completo de ML
- Split correcto **train / val / test** antes de cualquier preprocesado.
- `StandardScaler` ajustado **sólo** con train y aplicado a val y test (evita data leakage).
- Escalado del target para estabilizar el entrenamiento, con desescalado posterior al evaluar.

### 2. Preprocesamiento de variables mixtas
- Variables binarias `yes/no` → codificación 0/1.
- Variable ordinal `furnishingstatus` → **one-hot encoding** (no es estrictamente ordinal).
- Análisis de correlación para detectar multicolinealidad antes de modelar.

### 3. Arquitectura de red densa (MLP)
```
Input(13) → Dense(64, relu) + L2 → Dropout(0.2)
          → Dense(32, relu) + L2 → Dropout(0.2)
          → Dense(1, linear)
```
- Activación **ReLU** en capas ocultas para introducir no linealidad.
- Activación **linear** en la capa de salida (regresión).
- **L2** (`kernel_regularizer`) + **Dropout** como doble mecanismo anti-sobreajuste.

### 4. Compilación para regresión
| Componente | Elección | Por qué |
|---|---|---|
| Loss | `mse` | Penaliza fuerte los errores grandes, alineado con el RMSE de negocio |
| Optimizador | `Adam(lr=1e-3)` | Buen punto de partida en datasets pequeños/medios |
| Métricas | `mae` | Más interpretable en unidades de precio |

### 5. Callbacks
- **`EarlyStopping`** — para cuando `val_loss` deja de mejorar, recuperando los mejores pesos.
- **`ReduceLROnPlateau`** — reduce el `learning rate` × 0.5 si el entrenamiento se estanca.

### 6. Experimentación de hiperparámetros
Comparativa sistemática de `learning_rate` × `batch_size` registrando `val_mse` y épocas hasta convergencia. Regla de oro: **cambiar una sola cosa por experimento**.

### 7. Evaluación rigurosa
- Métricas en train / val / test para detectar over/underfitting.
- Gráfico **real vs predicho** y **distribución de residuos**.
- Análisis de predicciones con error > 10%.
- **Validación cruzada K-Fold (k=5)** para estimar varianza del modelo.
- **Comparación con baseline de regresión lineal**.

---

## 📊 Resultados

| Conjunto | MAE | RMSE | R² |
|---|---|---|---|
| Train | ~533K | ~760K | 0.82 |
| Val | ~740K | ~989K | 0.67 |
| **Test** | **~1.04M** | **~1.41M** | **0.61** |
| CV 5-fold (media) | — | ~1.12M ± 77K | 0.63 ± 0.05 |

| Modelo | RMSE test | R² test |
|---|---|---|
| Red Neuronal | ~1.41M | **0.61** |
| Regresión Lineal (baseline) | ~1.32M | 0.65 |

> **Criterio R² > 0.60 ✅** | **Criterio RMSE < 15% precio medio ⚠️** (~30%, igual que el baseline)
>
> El RMSE elevado es una limitación del dataset (n=545, alta dispersión en precios altos), no de la arquitectura. La regresión lineal tampoco lo alcanza, lo que confirma que el problema requiere más datos o ingeniería de variables.

---

## 🚀 Cómo ejecutar

```bash
# 1. Clonar el repositorio
git clone <url-del-repo>
cd <nombre-del-repo>

# 2. Instalar dependencias
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn joblib

# 3. Asegurarse de que Housing.csv está en el mismo directorio

# 4. Abrir el notebook
jupyter notebook rna_practica_housing.ipynb
```

Ejecutar las celdas en orden. El notebook genera automáticamente `modelo_housing.keras`, `scaler_housing.pkl` y `metadata_housing.pkl` al terminar.

---

## 🔮 Mejoras futuras

- Transformación logarítmica del target `log(price)` para reducir el sesgo de la cola derecha.
- Ingeniería de variables: `precio/m²`, `baños/habitaciones`, etc.
- Búsqueda automática de hiperparámetros con **Optuna** o **KerasTuner**.
- Comparar con modelos de ensemble tabulares: **XGBoost**, **LightGBM**.
- Ampliar el dataset o cruzarlo con datos externos (ubicación GPS, año de construcción...).

---

## 📚 Referencias

- [Keras — Sequential model guide](https://keras.io/guides/sequential_model/)
- [Keras — Training & evaluation](https://keras.io/guides/training_with_built_in_methods/)
- [Deep Learning — Goodfellow, Bengio, Courville](https://www.deeplearningbook.org/)
- [Dataset original en Kaggle](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset)

