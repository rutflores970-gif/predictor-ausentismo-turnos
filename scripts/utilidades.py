"""
UTILIDADES COMPARTIDAS
======================
Funciones que usan varias partes del proyecto (simulador, notebooks y app).
Se centralizan acá para que TODO el proyecto use exactamente la misma lógica:
si la app calculara "franja" distinto que el notebook, las predicciones serían inválidas.

Contenido:
  - franja_horaria():          clasifica una hora en mañana / mediodía / tarde
  - crear_caracteristicas():   etapa 5 (ingeniería de características)
  - construir_preprocesador(): escalado + One-Hot Encoding
  - crear_modelos():           los 3 algoritmos comparados
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Definición de columnas según su tipo (cada tipo recibe un tratamiento distinto)

OBJETIVO = "ausente"                                        # 1 = faltó, 0 = asistió
CARACTERISTICAS_NUMERICAS = ["anticipacion_dias", "ausencias_previas"]   # se ESCALAN
CARACTERISTICAS_BINARIAS = ["cliente_nuevo", "recordatorio"]            # ya son 0/1
CARACTERISTICAS_CATEGORICAS = ["servicio", "canal", "franja", "dia_semana"]  # One-Hot
TODAS_LAS_CARACTERISTICAS = (
    CARACTERISTICAS_NUMERICAS + CARACTERISTICAS_BINARIAS + CARACTERISTICAS_CATEGORICAS
)

NOMBRES_DIAS = {0: "lunes", 1: "martes", 2: "miercoles", 3: "jueves",
                4: "viernes", 5: "sabado", 6: "domingo"}


def franja_horaria(hora):
    """Devuelve 'manana' (antes de las 12), 'mediodia' (12 a 15:59) o 'tarde' (16 en adelante)."""
    return np.select([hora < 12, hora < 16], ["manana", "mediodia"], default="tarde")


def crear_caracteristicas(df):
    df = df.copy()
    df["anticipacion_dias"] = (df["fecha_turno"] - df["fecha_reserva"]).dt.days
    df["dia_semana"] = df["fecha_turno"].dt.dayofweek.map(NOMBRES_DIAS)
    hora = pd.to_datetime(df["hora_turno"], format="%H:%M").dt.hour
    df["franja"] = franja_horaria(hora)
    columnas = TODAS_LAS_CARACTERISTICAS + ([OBJETIVO] if OBJETIVO in df.columns else [])
    return df[columnas]


def construir_preprocesador():
    return ColumnTransformer(
        transformers=[
            ("numericas", StandardScaler(), CARACTERISTICAS_NUMERICAS),
            ("binarias", "passthrough", CARACTERISTICAS_BINARIAS),
            ("categoricas", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             CARACTERISTICAS_CATEGORICAS),
        ]
    )


def crear_modelos(semilla=42):

    return {
        "Regresión logística": Pipeline([
            ("pre", construir_preprocesador()),
            ("modelo", LogisticRegression(max_iter=1000, class_weight="balanced",
                                          random_state=semilla)),
        ]),
        "Árbol de decisión": Pipeline([
            ("pre", construir_preprocesador()),
            ("modelo", DecisionTreeClassifier(max_depth=4, min_samples_leaf=30,
                                              class_weight="balanced",
                                              random_state=semilla)),
        ]),
        "Random Forest": Pipeline([
            ("pre", construir_preprocesador()),
            ("modelo", RandomForestClassifier(n_estimators=100, max_depth=6,
                                              min_samples_leaf=20,
                                              class_weight="balanced",
                                              random_state=semilla, n_jobs=1)),
        ]),
    }
