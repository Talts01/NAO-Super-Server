import asyncio
import websockets
import json
import wave
import numpy as np

async def stream_audio_file(uri, wav_path):
    """
    Legge un file WAV locale e invia l'audio simulando un microfono in tempo reale.
    Rileva se il file è stereo ed estrae automaticamente il canale mono.
    :param uri: Indirizzo WebSocket del server audio
    :param wav_path: Percorso del file WAV da inviare
    """
    print(f"Preparazione del file audio: {wav_path}")
    
    try:
        with wave.open(wav_path, 'rb') as wf:
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()
            samp_width = wf.getsampwidth()
            
            if sample_rate != 16000 or channels != 1:
                print(f"⚠️ [ATTENZIONE] Il file WAV è {sample_rate}Hz a {channels} canali.")
                print("Il modello AI si aspetta 16000Hz Mono. Questo causerà un effetto 'pitch shift' e risultati errati!")

            async with websockets.connect(uri, ping_interval=20, ping_timeout=30) as websocket:
                print(f"Connesso al Server Audio: {uri}")
                
                chunk_size = 16000
                
                while True:
                    data = wf.readframes(chunk_size)
                    
                    if not data:
                        wf.rewind()
                        data = wf.readframes(chunk_size)
                        
                    actual_frames = len(data) // (samp_width * channels)
                    chunk_duration = actual_frames / sample_rate
                    
                    samples = np.frombuffer(data, dtype=np.int16)
                    if channels > 1:
                        # Estrazione del primo canale se stereo
                        samples = samples.reshape(-1, channels)[:, 0]
                    
                    payload = {
                        "type": "audio",
                        "data": samples.tolist()
                    }
                    
                    await websocket.send(json.dumps(payload))
                    
                    try:
                        response = await asyncio.wait_for(websocket.recv(), timeout=0.01)
                        parsed = json.loads(response)
                        
                        label = parsed.get("label", "Sconosciuto")
                        conf = parsed.get("confidence", 0.0)
                        print(f"[Client] Server Audio ha risposto: {label} ({conf:.2f})")
                            
                    except asyncio.TimeoutError:
                        pass
                    
                    # Regola la velocità del flusso per simulare il tempo reale
                    if chunk_duration > 0:
                        await asyncio.sleep(chunk_duration)

    except Exception as e:
        print(f"Errore di rete o file: {e}")

if __name__ == "__main__":
    WAV_FILE = r'C:\Users\Walter\Desktop\audio_dog.wav'
    SERVER_URI = "ws://127.0.0.1:8765"
    asyncio.run(stream_audio_file(SERVER_URI, WAV_FILE))