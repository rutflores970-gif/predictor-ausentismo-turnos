"""
ETAPA 2 - RECOLECCIÓN DE DATOS
==========================================
Genera el historial de turnos de una peluquería / centro de estética ficticio y lo
guarda en datos/crudos/turnos_crudo.csv.

"""
from pathlib import Path

import numpy as np
import pandas as pd

from utilidades import franja_horaria

PARAMETROS = {
    "semilla": 42,                    
    "n_turnos": 3000,                
    "fecha_inicio": "2026-01-01",     
    "fecha_fin": "2026-11-30",
    "anticipacion_max": 30,           

    "servicios": {"corte": 0.50, "color": 0.25, "manicura": 0.25},
    "canales": {"whatsapp": 0.50, "web": 0.30, "telefono": 0.20},
    "prob_cliente_nuevo": 0.30,     
    "prob_recordatorio": 0.60,        
    "ausencias_previas_media": 0.6,   

    # Modelo de probabilidad de ausencia
    "prob_base": 0.04,                
    "peso_cliente_nuevo": 0.14,       
    "peso_ausencia_previa": 0.13,     
    "peso_por_dia_anticipacion": 0.008, 
    "peso_recordatorio": -0.14,      
    "peso_canal": {"whatsapp": 0.0, "telefono": -0.04, "web": 0.10},  
    "peso_servicio": {"corte": 0.0, "color": -0.03, "manicura": -0.02},  
    "peso_franja": {"manana": 0.05, "mediodia": 0.0, "tarde": 0.06},     
    "peso_lunes": 0.07,              
    "prob_min": 0.02,              
    "prob_max": 0.85,

    "pct_duplicados": 0.02,
    "pct_variantes_texto": 0.15,
    "pct_fecha_otro_formato": 0.03,
    "pct_ausencias_negativas": 0.01,
    "pct_canal_nulo": 0.03,
    "pct_estado_nulo": 0.015,
    "pct_fechas_invertidas": 0.005,
}

def simular_turnos(n, semilla, p=PARAMETROS):
    """Devuelve un DataFrame de n turnos con su resultado (estado) ya sorteado."""
    rng = np.random.default_rng(semilla)

    dias = pd.date_range(p["fecha_inicio"], p["fecha_fin"], freq="D")
    dias_habiles = dias[dias.dayofweek < 6]           
    fecha_turno = rng.choice(dias_habiles.values, size=n)
    fecha_turno = pd.to_datetime(fecha_turno)

    horarios = [f"{h:02d}:{m:02d}" for h in range(9, 19) for m in (0, 30)]
    hora_turno = rng.choice(horarios, size=n)
    hora_num = np.array([int(h[:2]) for h in hora_turno])

    anticipacion = rng.integers(1, p["anticipacion_max"] + 1, size=n)
    fecha_reserva = fecha_turno - pd.to_timedelta(anticipacion, unit="D")

    servicio = rng.choice(list(p["servicios"]), size=n, p=list(p["servicios"].values()))
    canal = rng.choice(list(p["canales"]), size=n, p=list(p["canales"].values()))
    es_nuevo = rng.random(n) < p["prob_cliente_nuevo"]
    recordatorio = rng.random(n) < p["prob_recordatorio"]

    previas = np.where(es_nuevo, 0,
                       np.minimum(rng.poisson(p["ausencias_previas_media"], size=n), 4))

    franja = franja_horaria(hora_num)
    prob = (
        p["prob_base"]
        + p["peso_cliente_nuevo"] * es_nuevo
        + p["peso_ausencia_previa"] * previas
        + p["peso_por_dia_anticipacion"] * anticipacion
        + p["peso_recordatorio"] * recordatorio
        + pd.Series(canal).map(p["peso_canal"]).to_numpy()
        + pd.Series(servicio).map(p["peso_servicio"]).to_numpy()
        + pd.Series(franja).map(p["peso_franja"]).to_numpy()
        + p["peso_lunes"] * (fecha_turno.dayofweek == 0)
    )
    prob = np.clip(prob, p["prob_min"], p["prob_max"])

    ausente = rng.random(n) < prob

    df = pd.DataFrame({
        "fecha_reserva": fecha_reserva,
        "fecha_turno": fecha_turno,
        "hora_turno": hora_turno,
        "servicio": servicio,
        "tipo_cliente": np.where(es_nuevo, "nuevo", "recurrente"),
        "ausencias_previas": previas,
        "canal": canal,
        "recordatorio": np.where(recordatorio, "Sí", "No"),
        "estado": np.where(ausente, "No asistió", "Asistió"),
    })

    df = df.sort_values("fecha_turno", kind="stable").reset_index(drop=True)
    df.insert(0, "id_turno", np.arange(1001, 1001 + n))
    return df


def ensuciar_datos(df, semilla, p=PARAMETROS):
    """Devuelve una copia 'sucia' del dataset y un resumen de lo que se inyectó."""
    rng = np.random.default_rng(semilla + 1)   # otra semilla para no repetir sorteos
    n = len(df)
    sucio = df.copy()
    inyectado = {}

    def filas(pct):
        """Elige al azar un porcentaje de filas (sin repetir)."""
        return rng.choice(n, size=max(1, int(n * pct)), replace=False)

    def variante(texto):
        opciones = [texto.upper(), texto.capitalize(), texto + " ", " " + texto, texto]
        return opciones[rng.integers(0, len(opciones))]

    for columna in ["servicio", "tipo_cliente", "canal"]:
        idx = filas(p["pct_variantes_texto"])
        sucio[columna] = sucio[columna].astype(object)
        sucio.loc[idx, columna] = sucio.loc[idx, columna].map(variante)
    idx_tel = sucio.index[sucio["canal"].str.strip().str.lower() == "telefono"]
    sucio.loc[idx_tel[: len(idx_tel) // 2], "canal"] = "Teléfono"   # con tilde
    sucio["recordatorio"] = sucio["recordatorio"].map(
        lambda v: rng.choice([v, v.lower(), v.upper(), v.replace("í", "i")]))
    inyectado["textos con variantes"] = "≈15% de servicio, tipo_cliente y canal"

    variantes_estado = {
        "Asistió": ["Asistió", "asistio", "ASISTIÓ", "Asistio "],
        "No asistió": ["No asistió", "no asistio", "Faltó", "FALTÓ", "falta"],
    }
    sucio["estado"] = sucio["estado"].map(
        lambda v: rng.choice(variantes_estado[v]))
    inyectado["variantes de estado"] = "Asistió/asistio/ASISTIÓ..., No asistió/Faltó/falta..."

    sucio["fecha_reserva"] = sucio["fecha_reserva"].dt.strftime("%Y-%m-%d")
    sucio["fecha_turno"] = sucio["fecha_turno"].dt.strftime("%Y-%m-%d")
    idx = filas(p["pct_fecha_otro_formato"])
    sucio.loc[idx, "fecha_reserva"] = pd.to_datetime(
        sucio.loc[idx, "fecha_reserva"]).dt.strftime("%d/%m/%Y")
    inyectado["fecha_reserva en dd/mm/aaaa"] = len(idx)

    idx = filas(p["pct_ausencias_negativas"])
    sucio.loc[idx, "ausencias_previas"] = -1
    inyectado["ausencias_previas negativas"] = len(idx)

    idx = filas(p["pct_fechas_invertidas"])
    turnos = pd.to_datetime(sucio.loc[idx, "fecha_turno"])
    sucio.loc[idx, "fecha_reserva"] = (turnos + pd.Timedelta(days=3)).dt.strftime("%Y-%m-%d")
    inyectado["reserva posterior al turno"] = len(idx)

    idx = filas(p["pct_canal_nulo"])
    sucio.loc[idx, "canal"] = np.nan
    inyectado["canal nulo"] = len(idx)
    idx = filas(p["pct_estado_nulo"])
    sucio.loc[idx, "estado"] = np.nan
    inyectado["estado nulo"] = len(idx)

    idx = filas(p["pct_duplicados"])
    sucio = pd.concat([sucio, sucio.iloc[idx]]).sort_values(
        "id_turno", kind="stable").reset_index(drop=True)
    inyectado["filas duplicadas"] = len(idx)

    return sucio, inyectado

def main():
    raiz = Path(__file__).resolve().parents[1]
    salida = raiz / "datos" / "crudos" / "turnos_crudo.csv"
    salida.parent.mkdir(parents=True, exist_ok=True)

    limpio = simular_turnos(PARAMETROS["n_turnos"], PARAMETROS["semilla"])
    tasa = (limpio["estado"] == "No asistió").mean()
    print(f"Turnos simulados: {len(limpio)}  |  tasa real de ausencia: {tasa:.1%}")

    crudo, inyectado = ensuciar_datos(limpio, PARAMETROS["semilla"])
    crudo.to_csv(salida, index=False, encoding="utf-8")
    print(f"Dataset crudo guardado en: {salida}  ({len(crudo)} filas)")
    print("Errores inyectados a propósito:")
    for problema, cantidad in inyectado.items():
        print(f"  - {problema}: {cantidad}")


if __name__ == "__main__":
    main()
