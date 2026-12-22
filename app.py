"""
ETAPA 7 - APLICACIÓN WEB (Streamlit)
====================================
Predictor de riesgo de ausentismo en turnos.
Permite a una persona NO técnica (dueño/a, recepción) cargar los datos de un turno y
obtener un nivel de riesgo (semáforo) con una acción sugerida.

Ejecución local:   streamlit run app.py
Despliegue:        Streamlit Community Cloud conectado al repositorio de GitHub
                   (archivo principal: app.py)

"""

import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "scripts"))
from utilidades import crear_caracteristicas, crear_modelos, OBJETIVO  # noqa: E402

st.set_page_config(page_title="Predictor de ausentismo en turnos", page_icon="📅", layout="wide")

COLORES = {"Verde": "#4C9F70", "Amarillo": "#E0A82E", "Rojo": "#C8553D"}
EMOJI = {"Verde": "🟢", "Amarillo": "🟡", "Rojo": "🔴"}
ACCIONES = {
    "Verde": "Enviar el **recordatorio estándar** (por ejemplo, un WhatsApp el día anterior).",
    "Amarillo": "Enviar un **recordatorio reforzado** y **pedir confirmación** 24 horas antes del turno.",
    "Rojo": "**Pedir seña** o **confirmar por llamada**. Considerar un sobreturno para ese horario.",
}
HORARIOS = [f"{h:02d}:{m:02d}" for h in range(9, 19) for m in (0, 30)]


# CARGA DE RECURSOS (con caché: se hace una sola vez, no en cada interacción)
@st.cache_resource
def cargar_modelo():
    """
    Carga el modelo entrenado. Si el archivo falta o fue guardado con otra versión de
    scikit-learn y no se puede leer, se reentrena en el momento con el CSV de entrenamiento
    (rápido: la regresión logística tarda milisegundos).
    """
    ruta = RAIZ / "modelos" / "modelo_ausentismo.joblib"
    try:
        return joblib.load(ruta), "cargado desde modelo_ausentismo.joblib"
    except (FileNotFoundError, ValueError, AttributeError, ImportError, KeyError):
        entrenamiento = pd.read_csv(RAIZ / "datos" / "procesados" / "entrenamiento.csv")
        modelo = crear_modelos()["Regresión logística"]
        modelo.fit(entrenamiento.drop(columns=OBJETIVO), entrenamiento[OBJETIVO])
        return modelo, "reentrenado al iniciar la app"


@st.cache_data
def cargar_tablas():
    historial = pd.read_csv(RAIZ / "datos" / "procesados" / "turnos_limpio.csv",
                            parse_dates=["fecha_reserva", "fecha_turno"])
    resultados = pd.read_csv(RAIZ / "modelos" / "resultados_modelos.csv", index_col=0)
    semaforo = pd.read_csv(RAIZ / "modelos" / "semaforo.csv").set_index("nivel")
    return historial, resultados, semaforo


modelo, origen_modelo = cargar_modelo()
historial, resultados, semaforo = cargar_tablas()


def clasificar(puntaje):
    """Convierte el puntaje del modelo en nivel de riesgo usando los umbrales guardados."""
    if puntaje >= semaforo.loc["Rojo", "umbral_desde"]:
        return "Rojo"
    if puntaje >= semaforo.loc["Amarillo", "umbral_desde"]:
        return "Amarillo"
    return "Verde"


def puntaje_de(turno):
    """turno: dict con los datos ingresados. Devuelve el puntaje de riesgo (0 a 1)."""
    fila = pd.DataFrame([turno])
    caracteristicas = crear_caracteristicas(fila)
    return float(modelo.predict_proba(caracteristicas)[0, 1])

# ENCABEZADO

st.title("📅 Predictor de riesgo de ausentismo en turnos")
st.caption("Proyecto Final – Ciencia de Datos · Flores Evelin · "
           "⚠️ Modelo entrenado con **datos simulados** ")

# BARRA LATERAL: formulario del turno

st.sidebar.header("Datos del turno")
servicio = st.sidebar.selectbox("Servicio", ["corte", "color", "manicura"])
tipo_cliente = st.sidebar.radio("Tipo de cliente", ["Recurrente", "Nuevo"], horizontal=True)
es_nuevo = tipo_cliente == "Nuevo"
ausencias_previas = st.sidebar.slider(
    "Ausencias previas del cliente", 0, 4, 0, disabled=es_nuevo,
    help="Un cliente nuevo no tiene historial: se toma 0.")
canal = st.sidebar.selectbox("Canal de reserva", ["whatsapp", "telefono", "web"])
recordatorio = st.sidebar.checkbox("¿Se enviará recordatorio?", value=True)

hoy = date.today()
fecha_reserva = st.sidebar.date_input("Fecha de la reserva", hoy)
sugerida = hoy + timedelta(days=7)
if sugerida.weekday() == 6:                       # si cae domingo, se corre al lunes
    sugerida += timedelta(days=1)
fecha_turno = st.sidebar.date_input("Fecha del turno", sugerida)
hora_turno = st.sidebar.selectbox("Hora del turno", HORARIOS, index=2)

# Validaciones de los datos ingresados 
anticipacion = (fecha_turno - fecha_reserva).days
errores = []
if anticipacion < 0:
    errores.append("La fecha del turno no puede ser anterior a la de la reserva.")
if fecha_turno.weekday() == 6:
    errores.append("El local no atiende los domingos (turnos de lunes a sábado).")

turno = {
    "fecha_reserva": pd.Timestamp(fecha_reserva), "fecha_turno": pd.Timestamp(fecha_turno),
    "hora_turno": hora_turno, "servicio": servicio, "cliente_nuevo": int(es_nuevo),
    "ausencias_previas": 0 if es_nuevo else ausencias_previas, "canal": canal,
    "recordatorio": int(recordatorio),
}

pestana_pred, pestana_eda, pestana_modelos, pestana_info = st.tabs(
    ["🔮 Predicción", "📊 Exploración de datos", "🏁 Comparación de modelos", "ℹ️ Acerca del proyecto"])


# PESTAÑA 1: PREDICCIÓN

with pestana_pred:
    st.subheader("Riesgo de ausencia de este turno")
    for e in errores:
        st.error(e)

    if not errores:
        if not 1 <= anticipacion <= 30:
            st.warning(f"La anticipación ({anticipacion} días) está fuera del rango con el que se "
                       "entrenó el modelo (1 a 30 días). Tomá el resultado con cautela.")

        puntaje = puntaje_de(turno)
        nivel = clasificar(puntaje)
        tasa = semaforo.loc[nivel, "tasa_real"] * 100

        col1, col2, col3 = st.columns(3)
        col1.metric("Nivel de riesgo", f"{EMOJI[nivel]} {nivel}")
        col2.metric("Anticipación de la reserva", f"{anticipacion} días")
        col3.metric(f"Ausencias reales en turnos {nivel.lower()}s", f"{tasa:.0f}%",
                    help="Porcentaje de turnos de este nivel que terminaron en ausencia, "
                         "medido en el conjunto de prueba (datos que el modelo no vio).")

        st.markdown(f"### Acción sugerida\n{ACCIONES[nivel]}")
        st.info(f"En el historial, de los turnos con nivel **{nivel}** faltó aproximadamente "
                f"**{tasa:.0f} de cada 100**. La tasa general es de "
                f"{historial['ausente'].mean() * 100:.0f} de cada 100. "
                "Es una **orientación**, no una certeza: la decisión final es de la persona.")

        # ¿Qué pasaría si cambiara la decisión sobre el recordatorio?
        st.markdown("### ¿Y si cambia el recordatorio?")
        alternativa = dict(turno, recordatorio=1 - turno["recordatorio"])
        nivel_alt = clasificar(puntaje_de(alternativa))
        texto_actual = "con recordatorio" if recordatorio else "sin recordatorio"
        texto_alt = "sin recordatorio" if recordatorio else "con recordatorio"
        a, b = st.columns(2)
        a.metric(f"Este turno {texto_actual}", f"{EMOJI[nivel]} {nivel}")
        b.metric(f"Mismo turno {texto_alt}", f"{EMOJI[nivel_alt]} {nivel_alt}")
        st.caption("El recordatorio es la única variable que el negocio puede controlar: "
                   "las demás son datos del cliente y de la reserva.")

        with st.expander("Ver los datos que usó el modelo"):
            st.dataframe(crear_caracteristicas(pd.DataFrame([turno])))

# PESTAÑA 2: EXPLORACIÓN

with pestana_eda:
    st.subheader("¿Qué factores se asocian con las ausencias?")
    datos = crear_caracteristicas(historial)
    k1, k2, k3 = st.columns(3)
    k1.metric("Turnos analizados", f"{len(datos):,}".replace(",", "."))
    k2.metric("Tasa general de ausentismo", f"{datos['ausente'].mean() * 100:.1f}%")
    k3.metric("Período simulado", f"{historial['fecha_turno'].min():%d/%m/%Y} – "
                                  f"{historial['fecha_turno'].max():%d/%m/%Y}")

    nombres = {"Cliente nuevo": "cliente_nuevo", "Recordatorio": "recordatorio",
               "Ausencias previas": "ausencias_previas", "Canal de reserva": "canal",
               "Servicio": "servicio", "Día de la semana": "dia_semana", "Franja horaria": "franja"}
    elegido = st.selectbox("Elegí una variable para ver su relación con las ausencias",
                           list(nombres))
    columna = nombres[elegido]
    tasas = datos.groupby(columna)["ausente"].agg(["mean", "size"])
    tasas["mean"] *= 100

    fig, ax = plt.subplots(figsize=(7, 3.8))
    barras = ax.bar(tasas.index.astype(str), tasas["mean"], color="#2E5E8C")
    ax.bar_label(barras, fmt="%.1f%%", padding=2)
    ax.axhline(datos["ausente"].mean() * 100, color="#C8553D", linestyle="--",
               label="Tasa general")
    ax.set_title(f"Ausentismo según: {elegido}")
    ax.set_xlabel(elegido)
    ax.set_ylabel("Turnos con ausencia (%)")
    ax.legend()
    st.pyplot(fig)
    st.caption("Las barras con pocos turnos (por ejemplo 3 o 4 ausencias previas) son poco estables.")

    with st.expander("Ver tabla de cantidades"):
        st.dataframe(tasas.rename(columns={"mean": "% de ausencia", "size": "turnos"}))
    st.markdown("#### Mapa de calor de correlaciones")
    st.image(str(RAIZ / "graficos" / "07_mapa_calor_correlacion.png"))

# PESTAÑA 3: COMPARACIÓN DE MODELOS

with pestana_modelos:
    st.subheader("Comparación de los 3 modelos")
    st.write(f"El modelo usado en la app es la **{semaforo['nombre_modelo'].iloc[0]}** "
             f"({origen_modelo}). Se eligió por su F1 en validación cruzada, su rapidez "
             "y porque sus resultados se pueden explicar.")

    columnas_tecnicas = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    st.markdown("#### Calidad de las predicciones (conjunto de prueba)")
    st.dataframe(resultados[columnas_tecnicas].round(3))
    st.markdown("#### Eficiencia computacional")
    columnas_efic = [c for c in resultados.columns if "(s)" in c or "(ms)" in c or "RAM" in c]
    st.dataframe(resultados[columnas_efic].round(3))
    st.bar_chart(resultados[["entrenamiento (s) [100.000 filas]"]])
    st.caption("Tiempo de entrenamiento con 100.000 turnos: el Random Forest es mucho más lento.")

    st.markdown("#### Qué significan estas métricas, en palabras simples")
    rojo = semaforo.loc["Rojo"]
    st.write(
        f"- **Recall:** de cada 100 ausencias reales, el modelo detecta unas "
        f"{resultados.loc[semaforo['nombre_modelo'].iloc[0], 'recall'] * 100:.0f}.\n"
        f"- **Precision:** de cada 100 alertas del modelo, solo unas "
        f"{resultados.loc[semaforo['nombre_modelo'].iloc[0], 'precision'] * 100:.0f} son ausencias "
        "reales; el resto son **falsas alarmas** (un recordatorio de más, que es barato).\n"
        f"- **Semáforo:** los turnos en **rojo** faltaron el {rojo['tasa_real'] * 100:.0f}% de las "
        f"veces, contra el {semaforo.loc['Verde', 'tasa_real'] * 100:.0f}% de los **verdes**.")

    c1, c2 = st.columns(2)
    c1.image(str(RAIZ / "graficos" / "08_matrices_confusion.png"))
    c2.image(str(RAIZ / "graficos" / "09_curvas_roc.png"))
    c3, c4 = st.columns(2)
    c3.image(str(RAIZ / "graficos" / "11_importancia_variables.png"))
    c4.image(str(RAIZ / "graficos" / "12_semaforo_riesgo.png"))

# PESTAÑA 4: ACERCA DEL PROYECTO

with pestana_info:
    st.subheader("Acerca del proyecto")
    st.markdown("""
**Problema:** los negocios que trabajan con turnos pierden ingresos y capacidad cuando el cliente
no asiste y no avisa. Esta herramienta estima el **riesgo de ausencia** de cada turno para que el
negocio pueda actuar a tiempo (recordatorio, confirmación, seña).

**Cómo funciona:** un modelo de aprendizaje automático (regresión logística) aprende, a partir del
historial de turnos, qué combinaciones de características se asocian a las ausencias. Para un
turno nuevo devuelve un puntaje que se traduce en un **semáforo**.

**Variables que usa:** servicio, tipo de cliente, ausencias previas, canal de reserva, recordatorio,
anticipación de la reserva, día de la semana y franja horaria.
No usa edad, género ni datos personales.

#### ⚠️ Límites de validez
- Los datos son **simulados**: los resultados demuestran la **metodología**, no el desempeño en un negocio real.
- El modelo **no es transferible** a otro negocio o rubro sin reentrenarlo con sus datos reales.
- El puntaje es una **orientación**, no una certeza. **El modelo sugiere, la persona decide.**
  No debe usarse para rechazar clientes automáticamente.
- Fuera del rango de entrenamiento (reservas con más de 30 días de anticipación, turnos en domingo,
  horarios fuera de 9:00–19:00) el resultado no es confiable.
""")
