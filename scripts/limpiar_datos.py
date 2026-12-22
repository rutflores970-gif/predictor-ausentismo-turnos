
# ETAPA 3 - LIMPIEZA Y PREPARACIÓN DE DATOS

import re
import unicodedata
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RUTA_CRUDO = RAIZ / "datos" / "crudos" / "turnos_crudo.csv"
RUTA_LIMPIO = RAIZ / "datos" / "procesados" / "turnos_limpio.csv"
RUTA_DIAGNOSTICO = RAIZ / "datos" / "procesados" / "diagnostico_calidad.csv"

SERVICIOS_VALIDOS = {"corte", "color", "manicura"}
CANALES_VALIDOS = {"whatsapp", "web", "telefono"}

# 1) CARGA CON MANEJO DE EXCEPCIONES

def cargar_datos(ruta):
    try:
        df = pd.read_csv(ruta, encoding="utf-8")
    except FileNotFoundError:
        print(f"No se encontró el archivo: {ruta}")
        print("        Ejecutá primero:  python scripts/generar_datos.py")
        return None
    except pd.errors.EmptyDataError:
        print(f"El archivo está vacío: {ruta}")
        return None
    except UnicodeDecodeError:
        print(f"Problema de codificación (se esperaba UTF-8): {ruta}")
        return None
    else:
        print(f"Archivo cargado: {len(df)} filas y {df.shape[1]} columnas")
        return df
    finally:
        print("Intento de lectura finalizado")

# 2) FUNCIONES DE LIMPIEZA 

def normalizar_texto(serie):
    def limpiar_uno(valor):
        if pd.isna(valor):
            return valor
        texto = unicodedata.normalize("NFKD", str(valor))          
        texto = "".join(c for c in texto if not unicodedata.combining(c)) 
        return re.sub(r"\s+", " ", texto).strip().lower()
    return serie.map(limpiar_uno)


def convertir_fechas(serie, nombre):
    try:
        resultado = pd.to_datetime(serie, format="%Y-%m-%d", errors="raise")
    except ValueError:
        resultado = pd.to_datetime(serie, format="%Y-%m-%d", errors="coerce")
        pendientes = resultado.isna() & serie.notna()
        resultado[pendientes] = pd.to_datetime(
            serie[pendientes], format="%d/%m/%Y", errors="coerce")
        print(f"'{nombre}': {int(pendientes.sum())} fechas estaban en otro formato "
              f"(dd/mm/aaaa) y fueron convertidas")
    else:
        print(f" '{nombre}': todas las fechas tenían el formato correcto")
    finally:
        print(f"Conversión de '{nombre}' finalizada")
    return resultado

# 3) DIAGNÓSTICO: contar cada problema ANTES y DESPUÉS de limpiar

def diagnosticar(df):

    def es_fecha(col):
        return pd.api.types.is_datetime64_any_dtype(df[col])

    def fechas_invalidas(col):
        if es_fecha(col):
            return 0
        iso = pd.to_datetime(df[col], format="%Y-%m-%d", errors="coerce")
        return int(iso.isna().sum())        

    def con_espacios(col):
        if df[col].dtype != object and not pd.api.types.is_string_dtype(df[col]):
            return 0
        s = df[col].dropna().astype(str)
        return int((s != s.str.strip()).sum())

    f_res = df["fecha_reserva"] if es_fecha("fecha_reserva") else pd.to_datetime(
        df["fecha_reserva"], format="%Y-%m-%d", errors="coerce")
    f_tur = df["fecha_turno"] if es_fecha("fecha_turno") else pd.to_datetime(
        df["fecha_turno"], format="%Y-%m-%d", errors="coerce")

    return {
        "Filas totales": len(df),
        "Filas duplicadas exactas": int(df.duplicated().sum()),
        "Valores nulos (total)": int(df.isnull().sum().sum()),
        "Nulos en canal": int(df["canal"].isnull().sum()),
        "Nulos en el resultado (estado/ausente)": int(
            df["estado" if "estado" in df.columns else "ausente"].isnull().sum()),
        "Fechas de reserva con formato no estándar": fechas_invalidas("fecha_reserva"),
        "Fechas de turno con formato no estándar": fechas_invalidas("fecha_turno"),
        "Reserva posterior al turno (incoherente)": int((f_res > f_tur).sum()),
        "ausencias_previas negativas (fuera de rango)": int((df["ausencias_previas"] < 0).sum()),
        "Textos con espacios sobrantes": sum(
            con_espacios(c) for c in ["servicio", "tipo_cliente", "canal", "estado"]
            if c in df.columns),
        "Variantes distintas de 'servicio'": int(df["servicio"].nunique()),
        "Variantes distintas de 'canal'": int(df["canal"].nunique()),
        "Variantes distintas del resultado": int(
            df["estado" if "estado" in df.columns else "ausente"].nunique()),
    }

# 4) LIMPIEZA COMPLETA 

def limpiar(df):
    df = df.copy()

    n = len(df)
    df = df.drop_duplicates()
    print(f"Duplicados eliminados: {n - len(df)}")

    for columna in ["servicio", "tipo_cliente", "canal", "recordatorio", "estado"]:
        df[columna] = normalizar_texto(df[columna])

    df["fecha_reserva"] = convertir_fechas(df["fecha_reserva"], "fecha_reserva")
    df["fecha_turno"] = convertir_fechas(df["fecha_turno"], "fecha_turno")


    equivalencias = {"asistio": 0, "no asistio": 1, "falto": 1, "falta": 1}
    df["ausente"] = df["estado"].map(equivalencias)
    n = len(df)
    df = df.dropna(subset=["ausente"])
    print(f"Filas sin resultado (no se pueden usar para entrenar) eliminadas: {n - len(df)}")
    df["ausente"] = df["ausente"].astype(int)

    df["cliente_nuevo"] = df["tipo_cliente"].map({"nuevo": 1, "recurrente": 0})
    df["recordatorio"] = df["recordatorio"].map({"si": 1, "no": 0})

    n = len(df)
    df = df[df["fecha_reserva"] <= df["fecha_turno"]]
    print(f"Filas con reserva posterior al turno eliminadas: {n - len(df)}")

    negativos = df["ausencias_previas"] < 0
    mediana_recurrentes = df.loc[(df["cliente_nuevo"] == 0) & ~negativos,
                                 "ausencias_previas"].median()
    df.loc[negativos & (df["cliente_nuevo"] == 1), "ausencias_previas"] = 0
    df.loc[negativos & (df["cliente_nuevo"] == 0), "ausencias_previas"] = mediana_recurrentes
    print(f"Valores negativos de ausencias_previas corregidos: {int(negativos.sum())}")

    moda_canal = df["canal"].mode()[0]
    nulos_canal = int(df["canal"].isnull().sum())
    df["canal"] = df["canal"].fillna(moda_canal)
    print(f"Nulos de canal imputados con la moda ('{moda_canal}'): {nulos_canal}")

    assert set(df["servicio"].unique()) <= SERVICIOS_VALIDOS, "Servicio inesperado"
    assert set(df["canal"].unique()) <= CANALES_VALIDOS, "Canal inesperado"

    columnas = ["id_turno", "fecha_reserva", "fecha_turno", "hora_turno", "servicio",
                "cliente_nuevo", "ausencias_previas", "canal", "recordatorio", "ausente"]
    df = df[columnas].astype({"ausencias_previas": int, "cliente_nuevo": int,
                              "recordatorio": int})
    return df.reset_index(drop=True)

# 5) GUARDADO CON MANEJO DE EXCEPCIONES

def guardar_datos(df, ruta):
    try:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(ruta, index=False, encoding="utf-8")
    except PermissionError:
        print(f"Sin permiso para escribir en {ruta} (¿está abierto en Excel?)")
        return False
    else:
        print(f"Archivo guardado: {ruta.name} ({len(df)} filas)")
        return True
    finally:
        print("Intento de guardado finalizado")

# PROGRAMA PRINCIPAL

def main():
    df_crudo = cargar_datos(RUTA_CRUDO)
    if df_crudo is None:          
        return

    antes = diagnosticar(df_crudo)
    df_limpio = limpiar(df_crudo)
    despues = diagnosticar(df_limpio)

    tabla = pd.DataFrame({"antes": antes, "despues": despues})
    tabla.index.name = "problema"
    print("\nDIAGNÓSTICO ANTES Y DESPUÉS DE LA LIMPIEZA")
    print(tabla.to_string())

    guardar_datos(df_limpio, RUTA_LIMPIO)
    guardar_datos(tabla.reset_index(), RUTA_DIAGNOSTICO)


if __name__ == "__main__":
    main()
