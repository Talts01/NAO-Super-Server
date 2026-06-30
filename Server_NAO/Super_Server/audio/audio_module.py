import asyncio
import json
import numpy as np
import torch
import websockets
from pathlib import Path
import onnxruntime as ort

from Super_Server.audio.model.train_gpu import MLP
from Super_Server.audio.audio_embeddings_extractor import AudioEmbeddingsExtractor
from Super_Server.shared_state import robot_state

SAMPLE_RATE = 16000
BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / ".." / ".." / "config.json"

try:
    with open(str(CONFIG_PATH), 'r', encoding='utf-8') as f:
        config_data = json.load(f)
        SAMPLE_RATE = config_data.get("modelli_ai", {}).get("audio_sample_rate_hz", 16000)
        window_sec = config_data.get("audio", {}).get("window_size_secondi", 5.0)
        buffer_sec = config_data.get("audio", {}).get("buffer_size_secondi", 60.0)
except Exception:
    window_sec = 5.0
    buffer_sec = 60.0

WINDOW_SIZE = int(window_sec * SAMPLE_RATE)
HOP_SAMPLES = int((window_sec / 2) * SAMPLE_RATE)
BUFFER_SIZE = int(buffer_sec * SAMPLE_RATE)

MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "bark_mlp_onnx.onnx"
LABELS_PATH = MODEL_DIR / "labels.json"

class AudioBuffer:
    """
    Buffer circolare per la memorizzazione dei campioni audio in tempo reale.
    Gestisce l'inserimento e l'estrazione delle finestre di analisi.
    """
    def __init__(self, buffer_size, window_size):
        """
        Inizializza il buffer.
        :param buffer_size: Dimensione massima del buffer in campioni
        :param window_size: Dimensione della finestra di analisi in campioni
        """
        self.buffer_size = buffer_size
        self.window_size = window_size
        self.buffer = np.zeros(self.buffer_size, dtype=np.float32)
        self.total_samples_count = 0

    def append(self, data):
        """
        Aggiunge nuovi campioni al buffer circolare.
        :param data: Array numpy di campioni audio
        """
        n = len(data)
        if self.total_samples_count + n <= self.buffer_size:
            self.buffer[self.total_samples_count:self.total_samples_count + n] = data
            self.total_samples_count += n
        else:
            if n < self.buffer_size:
                self.buffer[:-n] = self.buffer[n:]
                self.buffer[-n:] = data
            else:
                self.buffer[:] = data[-self.buffer_size:]
            self.total_samples_count = self.buffer_size

    def is_ready(self):
        """
        Verifica se il buffer contiene abbastanza campioni per un'analisi.
        :return: True se pronto, False altrimenti
        """
        return self.total_samples_count >= self.window_size

    def get_last_window(self):
        """
        Estrae l'ultima finestra di campioni per l'inferenza.
        :return: Array numpy contenente l'ultima finestra audio
        """
        if self.total_samples_count < self.buffer_size:
            start = max(0, self.total_samples_count - self.window_size)
            return self.buffer[start:self.total_samples_count]
        else:
            return self.buffer[-self.window_size:]

def load_classifier():
    """
    Carica la sessione ONNX del classificatore MLP e l'elenco delle classi di output.
    :return: Tupla contene (sessione_onnx, etichette_classi, device)
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(LABELS_PATH, "r") as f:
        labels = json.load(f)["class_order"]
        
    print(f"[Audio] Caricamento Modello MLP ONNX da: {MODEL_PATH}")
    mlp_session = ort.InferenceSession(str(MODEL_PATH))
    return mlp_session, labels, device

def prepare_embedding(embedding):
    """
    Prepara il tensore dell'embedding effettuando il corretto dimensionamento.
    :param embedding: Array o tensore dell'embedding
    :return: Tensore PyTorch normalizzato
    """
    if isinstance(embedding, np.ndarray):
        emb = torch.from_numpy(embedding).float()
    else:
        emb = embedding.float()
    if emb.ndim == 1:
        emb = emb.unsqueeze(0)
    elif emb.ndim == 2:
        emb = emb.mean(dim=0, keepdim=True)
    return emb

def classify(mlp_session, embedding, device, labels):
    """
    Esegue l'inferenza ONNX sul classificatore MLP per identificare la classe audio.
    :param mlp_session: Sessione di runtime ONNX
    :param embedding: Tensore dell'embedding audio
    :param device: Periferica di calcolo (cpu o cuda)
    :param labels: Lista delle etichette dei classi
    :return: Tupla contenente (etichetta_predetta, probabilità)
    """
    ort_inputs = {"input": embedding.cpu().numpy()}
    ort_outs = mlp_session.run(None, ort_inputs)
    
    logits = torch.tensor(ort_outs[0])
    probs = torch.softmax(logits, dim=-1)[0]
    idx = int(torch.argmax(probs))
    return labels[idx], probs.cpu().tolist()

def esegui_inferenza_audio(ring_buffer, extractor, model, device, labels):
    """
    Funzione di estrazione dell'embedding ed inferenza audio sincrona.
    Viene lanciata all'interno di un thread pool per non bloccare l'event loop.
    :param ring_buffer: Buffer circolare audio
    :param extractor: Estrattore Wav2Vec2
    :param model: Sessione ONNX del classificatore
    :param device: Dispositivo di calcolo
    :param labels: Etichette delle classi
    :return: Tupla (etichetta, confidenza)
    """
    current_window = ring_buffer.get_last_window()
    wav_tensor = torch.from_numpy(current_window)
    embedding = extractor.extract_embeddings(wav_tensor)
    embedding = prepare_embedding(embedding)
    label, probs = classify(model, embedding, device, labels)
    conf = float(max(probs))
    return label, conf

async def handle_audio_connection(ws, model, labels, device, extractor):
    """
    Gestisce la connessione WebSocket del client audio del NAO.
    Riceve i flussi audio grezzi, esegue l'inferenza concorrente e invia le risposte/comandi.
    :param ws: Connessione websocket attiva
    :param model: Sessione ONNX del classificatore
    :param labels: Etichette delle classi
    :param device: Dispositivo di calcolo
    :param extractor: Estrattore di embedding
    """
    print("[Audio] Client connesso!")
    ring_buffer = AudioBuffer(BUFFER_SIZE, WINDOW_SIZE)
    samples_since_last_call = 0
    hop_samples = HOP_SAMPLES

    async for msg in ws:
        try:
            payload = json.loads(msg)
            samples = np.array(payload["data"], np.float32) / 32768.0
            ring_buffer.append(samples)
            samples_since_last_call += len(samples)
            
            if ring_buffer.is_ready() and samples_since_last_call >= hop_samples:
                samples_since_last_call -= hop_samples
                
                label, conf = await asyncio.to_thread(
                    esegui_inferenza_audio, ring_buffer, extractor, model, device, labels
                )
                
                async with robot_state.state_lock:
                    trigger = robot_state.trigger_action
                    msg_to_send = getattr(robot_state, 'action_message', "Ciao cagnolino, ti vedo e ti sento!")
                    led = getattr(robot_state, 'led_color', "white")
                    if trigger:
                        robot_state.trigger_action = False

                if trigger:
                    await ws.send(json.dumps({
                        "type": "command", 
                        "action": "dog_detected",
                        "message": msg_to_send,
                        "led_color": "green"
                    }))
                    print(f"[Audio Server] Comando fisico inviato al NAO: '{msg_to_send}'")
                else:
                    await ws.send(json.dumps({
                        "type": "prediction", 
                        "label": label, 
                        "confidence": conf,
                        "led_color": led
                    }))
                
                async with robot_state.state_lock:
                    robot_state.update_audio(label, conf)
                robot_state.data_ready_event.set()
                
        except Exception as e:
            print(f"[Audio ERR] Errore: {e}")
            break

async def audio_websocket_server(host='0.0.0.0', port=8765):
    """
    Avvia il server WebSocket asincrono dedicato alla ricezione dell'audio.
    Inizializza preliminarmente i modelli di machine learning.
    :param host: Indirizzo IP su cui ascoltare
    :param port: Porta di ascolto
    """
    try:
        print("[Audio] Caricamento Modelli AI (Wav2Vec2 + MLP)...")
        model, labels, device = load_classifier() 
        extractor = AudioEmbeddingsExtractor(model_name="wav2vec2_base", device=device)
        
        print(f"[Audio] Server in ascolto su ws://{host}:{port}")
        async with websockets.serve(
            lambda ws: handle_audio_connection(ws, model, labels, device, extractor),
            host, port,
            max_size=None,
            ping_interval=20,
            ping_timeout=30
        ):
            await asyncio.Future()
    except asyncio.CancelledError:
        print(f"[Audio] Spegnimento server WebSocket completato. Porta {port} liberata.")
        raise