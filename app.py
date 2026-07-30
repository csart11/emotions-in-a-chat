import streamlit as st
import pandas as pd
import plotly.express as px
import time
from streamlit_autorefresh import st_autorefresh
import json
import os

CSV_PATH = 'chat.csv'

# -----------------------------
# Configuración
# -----------------------------
st.title("Analizador de emociones")

st.set_page_config(
    page_title="Analizador de emociones",
    layout="wide"
)

CONFIG_FILE = "config.json"

# Crear el archivo si no existe
if not os.path.exists(CONFIG_FILE):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {
                "canal": "",
                "estado": "detenido"
            },
            f,
            indent=4,
            ensure_ascii=False
        )

# Leer configuración actual
with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = json.load(f)

st.subheader("Configuración")

canal = st.text_input(
    "Nombre del streamer",
    value=config["canal"],
    key="canal"
)

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Guardar"):
        config["canal"] = st.session_state["canal"]

        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4, ensure_ascii=False)

        st.success("Canal guardado")

with col2:
    if st.button("Iniciar"):
        config["canal"] = st.session_state["canal"]
        config["estado"] = "ejecutando"

        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4, ensure_ascii=False)

        st.success("Collector iniciado")

with col3:
    if st.button("Detener"):
        config["estado"] = "detenido"

        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4, ensure_ascii=False)

        st.success("Collector detenido")

# Leer CSV
csv = pd.read_csv(CSV_PATH)

mapa = {
    0: "Alegría",
    1: "Enojo",
    2: "Tristeza",
    3: "Miedo",
    4: "neutral"
}

csv["Emoción"] = csv["Emoción"].map(mapa)

# Colores
COLORES = {
    "Alegría": "#FFD700",      # Amarillo
    "Tristeza": "#1F77B4",     # Azul
    "Enojo": "#D62728",        # Rojo
    "Neutral": "#AAB8AA",    # 
    "Miedo": "#9467BD"         # Lila
}

# Convertir timestamp
csv["timestamp"] = pd.to_datetime(csv["timestamp"])

# Hora actual
ahora = pd.Timestamp.now()

# -----------------------------
# Último minuto
# -----------------------------
ultimo_intervalo = ahora.floor("10s") - pd.Timedelta(seconds=10)

inicio = ultimo_intervalo - pd.Timedelta(seconds=50)

ultimo_minuto = csv[
    (csv["timestamp"] >= inicio) &
    (csv["timestamp"] <= ultimo_intervalo + pd.Timedelta(seconds=9.999))
]

# -----------------------------
# Conteo de emociones
# -----------------------------
conteo_minuto = ultimo_minuto["Emoción"].value_counts()

# -----------------------------
# Último mensaje
# -----------------------------
nuevo_mensaje = csv.tail(1)[["usuario", "mensaje"]]

# -----------------------------
# Serie de tiempo (cada 10 segundos)
# -----------------------------
conteo_tiempo = (
    ultimo_minuto
    .groupby([
        pd.Grouper(key="timestamp", freq="10s"),
        "Emoción"
    ])
    .size()
    .unstack(fill_value=0)
)

# Siempre mostrar exactamente los últimos 6 intervalos
ultimo_intervalo = ahora.floor("10s") - pd.Timedelta(seconds=10)

indice = pd.date_range(
    end=ultimo_intervalo,
    periods=6,
    freq="10s"
)

conteo_tiempo = conteo_tiempo.reindex(indice, fill_value=0)
conteo_tiempo.index.name = "timestamp"

# -----------------------------
# Datos para gráfico de áreas
# -----------------------------
conteo_largo = (
    conteo_tiempo
    .reset_index()
    .melt(
        id_vars="timestamp",
        var_name="Emoción",
        value_name="Cantidad"
    )
)

# -----------------------------
# Mostrar último mensaje
# -----------------------------
st.subheader("Último mensaje")
st.dataframe(nuevo_mensaje, use_container_width=True)

# -----------------------------
# Primera fila
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Mensajes por emoción")
    df_barras = conteo_minuto.reset_index()
    df_barras.columns = ["Emoción", "Cantidad"]

    fig_bar = px.bar(
        df_barras,
        x="Emoción",
        y="Cantidad",
        color="Emoción",
        color_discrete_map=COLORES
    )

    st.plotly_chart(fig_bar, use_container_width=True)

with col2:
    st.subheader("Distribución")

    fig_pie = px.pie(
        values=conteo_minuto.values,
        names=conteo_minuto.index,
        color=conteo_minuto.index,
        color_discrete_map=COLORES
    )

    st.plotly_chart(fig_pie, use_container_width=True)

# -----------------------------
# Segunda fila
# -----------------------------
col3, col4 = st.columns(2)

with col3:

    st.subheader("Evolución por emoción")

    fig_line = px.line(
        conteo_largo,
        x="timestamp",
        y="Cantidad",
        color="Emoción",
        color_discrete_map=COLORES
    )

    st.plotly_chart(fig_line, use_container_width=True)

with col4:

    st.subheader("Proporción de emociones")

    fig_area = px.area(
        conteo_largo,
        x="timestamp",
        y="Cantidad",
        color="Emoción",
        groupnorm="percent",
        color_discrete_map=COLORES
    )

    st.plotly_chart(fig_area, use_container_width=True)

# -----------------------------
# Actualizar cada segundo
# -----------------------------
st_autorefresh(interval=1000, key="refresh")