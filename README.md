# Predictor de riesgo de ausentismo en turnos

Herramienta que estima el riesgo de que un cliente no asista a un turno, para que un negocio con agenda
(peluquería, centro de estética, taller, etc.) pueda actuar a tiempo: recordatorio, confirmación o seña.
El caso de estudio es una peluquería / centro de estética ficticio.

> **Los datos son simulados.** Los resultados demuestran la metodología, no el desempeño en un negocio real.

## Enlace a la aplicación
https://predictor-ausentismo-turnos-9yubslfbru2mseki3kppu8.streamlit.app

## Estructura

| Carpeta / archivo | Contenido | Etapa |
|---|---|---|
| `scripts/generar_datos.py` | Simulador de datos | 2 |
| `scripts/limpiar_datos.py` | Limpieza automatizada con `try/except/else/finally` | 3 |
| `scripts/utilidades.py` | Funciones compartidas (características, modelos) | 5 |
| `notebooks/01_diagnostico_y_limpieza.ipynb` | Diagnóstico y limpieza paso a paso | 3 |
| `notebooks/02_analisis_exploratorio.ipynb` | EDA y visualización | 4 |
| `notebooks/03_caracteristicas_y_particion.ipynb` | Características, codificación y partición | 5 |
| `notebooks/04_modelado_y_evaluacion.ipynb` | Modelos, métricas, tiempo y RAM, semáforo | 6 |
| `datos/crudos/` | `turnos_crudo.csv` | 2 |
| `datos/procesados/` | Dataset limpio, particionado y codificado | 3 y 5 |
| `modelos/` | Modelo entrenado y tablas de resultados | 6 |
| `graficos/` | Gráficos del análisis y de la evaluación | 4 y 6 |
| `informes/Informe_Final.docx` | Informe final |
| `app.py` | https://predictor-ausentismo-turnos-9yubslfbru2mseki3kppu8.streamlit.app/ | 7 |

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
pip install jupyter                      # solo para abrir los notebooks

python scripts/generar_datos.py          # 1. genera datos/crudos/turnos_crudo.csv
python scripts/limpiar_datos.py          # 2. genera datos/procesados/turnos_limpio.csv
# 3. ejecutar en orden los notebooks 01 a 04 (generan particiones, modelo y gráficos)
streamlit run app.py                     # 4. abre la app en el navegador
```

Los notebooks se ejecutan desde su carpeta (`notebooks/`), por ejemplo en VS Code.

## Despliegue
La app se publica en **Streamlit Community Cloud** conectando este repositorio de GitHub (archivo principal: `app.py`).
