import asyncio
import json
import os
import random
from datetime import datetime
from model import load_model, classify_sentiment


import nest_asyncio
import pandas as pd
import websockets

# -----------------------------
# Configuración
# -----------------------------

CONFIG_FILE = "config.json"
CSV_FILE = "chat.csv"

# -----------------------------
# Cargar modelo
# -----------------------------

load_model()

ACCESS_TOKEN = ""
USERNAME = ""

# -----------------------------
# Crear CSV si no existe
# -----------------------------

if not os.path.exists(CSV_FILE):
    pd.DataFrame(columns=[
        "timestamp",
        "usuario",
        "mensaje",
        "Emoción"
    ]).to_csv(CSV_FILE, index=False)

nest_asyncio.apply()

# -----------------------------
# Leer configuración
# -----------------------------

def leer_config():
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

# -----------------------------
# Escuchar chat
# -----------------------------

async def escuchar_chat():

    uri = "wss://irc-ws.chat.twitch.tv:443"

    async with websockets.connect(uri) as ws:

        await ws.send(f"PASS oauth:{ACCESS_TOKEN}")
        await ws.send(f"NICK {USERNAME}")

        print("Bot conectado a Twitch.")

        canal_actual = ""
        estado_actual = "detenido"

        while True:

            # -----------------------------
            # Leer configuración
            # -----------------------------

            config = leer_config()

            canal = config["canal"].strip().lower()
            estado = config["estado"]

            # -----------------------------
            # Cambio de canal
            # -----------------------------

            if canal != canal_actual:

                if canal_actual != "":
                    await ws.send(f"PART #{canal_actual}")
                    print(f"Desconectado de {canal_actual}")

                canal_actual = canal

                if estado == "ejecutando" and canal_actual != "":
                    await ws.send(f"JOIN #{canal_actual}")
                    print(f"Conectado a {canal_actual}")

            # -----------------------------
            # Cambio de estado
            # -----------------------------

            if estado != estado_actual:

                estado_actual = estado

                if estado_actual == "detenido":

                    if canal_actual != "":
                        await ws.send(f"PART #{canal_actual}")
                        print("Collector detenido.")

                elif estado_actual == "ejecutando":

                    if canal_actual != "":
                        await ws.send(f"JOIN #{canal_actual}")
                        print(f"Collector iniciado en {canal_actual}")

            # Si está detenido no intenta leer mensajes
            if estado_actual == "detenido":
                await asyncio.sleep(1)
                continue

            # -----------------------------
            # Esperar mensajes (máximo 1 s)
            # -----------------------------

            try:

                mensaje = await asyncio.wait_for(ws.recv(), timeout=1)

            except asyncio.TimeoutError:
                continue

            # -----------------------------
            # Responder a PING
            # -----------------------------

            if mensaje.startswith("PING"):
                await ws.send("PONG :tmi.twitch.tv")
                continue

            if "PRIVMSG" not in mensaje:
                continue

            # -----------------------------
            # Guardar mensaje
            # -----------------------------

            try:

                usuario = mensaje.split("!", 1)[0][1:]
                texto = mensaje.split("PRIVMSG", 1)[1].split(":", 1)[1].strip()

                print(f"{usuario}: {texto}")

                emocion, confianza = classify_sentiment(texto)

                fila = pd.DataFrame([{
                    "timestamp": datetime.now(),
                    "usuario": usuario,
                    "mensaje": texto,
                    "Emoción": emocion   # Aquí irá BERT
                }])

                fila.to_csv(
                    CSV_FILE,
                    mode="a",
                    header=False,
                    index=False
                )

            except Exception as e:
                print(e)

# -----------------------------
# Ejecutar
# -----------------------------

asyncio.run(escuchar_chat())