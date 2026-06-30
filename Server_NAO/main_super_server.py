import asyncio
import sys

import json
import os
from Super_Server.video.video_module import video_tcp_server
from Super_Server.audio.audio_module import audio_websocket_server
from Super_Server.brain_module import decision_maker
from Super_Server.shared_state import robot_state

async def main():
    """
    Funzione principale che inizializza lo stato e avvia i server asincroni.
    Carica i parametri di rete dal file di configurazione centrale e avvia
    in parallelo i task per la gestione video TCP, audio WebSocket e la logica decisionale.
    """
    print("=== INIZIO SUPER SERVER UNIFICATO ===")
    
    await robot_state.init_async()
    
    config_path = os.path.join(os.path.dirname(__file__), 'config.json')
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
    except Exception as e:
        print(f"⚠️ [WARNING] File config.json non trovato o invalido ({e}). Uso default.")
        config = {}

    host = config.get("rete", {}).get("host_ip", "0.0.0.0")
    porta_video = config.get("rete", {}).get("porta_video_tcp", 8080)
    porta_audio = config.get("rete", {}).get("porta_audio_ws", 8765)
    
    print(f"[Sistema] Rete Config in uso: IP={host} | TCP Video={porta_video} | WS Audio={porta_audio}")
    
    task_video = asyncio.create_task(video_tcp_server(host, porta_video))
    task_audio = asyncio.create_task(audio_websocket_server(host, porta_audio))
    task_brain = asyncio.create_task(decision_maker())
    
    try:
        # Esecuzione concorrente di tutti i componenti della pipeline
        await asyncio.gather(task_video, task_audio, task_brain)
    except asyncio.CancelledError:
        print("\n[Sistema] Ricevuto segnale di spegnimento. Avvio chiusura asincrona...")
        raise

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[Sistema] Arresto richiesto dall'utente (CTRL+C).")
        print("✅ Tutte le porte di rete sono state liberate. Super Server spento con successo!")
        sys.exit(0)