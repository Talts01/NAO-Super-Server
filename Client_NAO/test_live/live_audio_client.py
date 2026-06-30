import asyncio
import websockets
import json
import sounddevice as sd
import numpy as np

async def live_audio_stream(uri):
    """
    Acquisisce dati audio grezzi in tempo reale dal microfono locale del PC
    e li trasmette in streaming tramite WebSocket al Super Server.
    Riceve ed elabora la risposta del server.
    :param uri: Indirizzo WebSocket del server audio (es. ws://127.0.0.1:8765)
    """
    print("Inizializzazione del microfono in corso...")
    
    try:
        async with websockets.connect(uri, ping_interval=20, ping_timeout=30) as ws:
            print(f"✅ Orecchie attive e connesse al Server: {uri}")
            
            chunk_size = 4000
            
            while True:
                def record_chunk():
                    rec = sd.rec(int(chunk_size), samplerate=16000, channels=1, dtype='float32', device=None)
                    sd.wait()
                    return rec
                
                recording = await asyncio.to_thread(record_chunk)
                print(f"Livello volume: {np.max(recording)}")
                
                recording_int16 = (recording.flatten() * 32767).astype(np.int16)
                
                payload = {
                    "type": "audio",
                    "data": recording_int16.tolist()
                }
                await ws.send(json.dumps(payload))
                
                try:
                    response = await asyncio.wait_for(ws.recv(), timeout=0.01)
                    parsed = json.loads(response)
                    
                    if parsed.get("type") == "command":
                        print(f"\n=======================================================")
                        print(f" 🤖 [FEEDBACK FISICO] AZIONE RICEVUTA DAL CERVELLO! ")
                        print(f" 🗣️ Il robot simulato dice: '{parsed.get('message')}'")
                        print(f"=======================================================\n")
                    else:
                        label = parsed.get("label", "Sconosciuto")
                        conf = parsed.get("confidence", 0.0)
                        if label == 'dog' and conf > 0.85:
                            print(f"🎙️ Sento un possibile abbaio... ({conf:.2f})")
                            
                except asyncio.TimeoutError:
                    pass

    except Exception as e:
        print(f"Errore Audio: {e}")

if __name__ == "__main__":
    SERVER_URI = "ws://127.0.0.1:8765"
    asyncio.run(live_audio_stream(SERVER_URI))