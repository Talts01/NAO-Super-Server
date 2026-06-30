import asyncio
import time
import json
import os
import csv
from datetime import datetime
from dataclasses import dataclass
from Super_Server.shared_state import robot_state

CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'config.json')
LOG_FILE_PATH = os.path.join(os.path.dirname(__file__), '..', 'log_interazioni.csv')

def init_csv_log():
    """
    Inizializza il file CSV di log inserendo l'intestazione se il file non esiste.
    """
    if not os.path.exists(LOG_FILE_PATH):
        with open(LOG_FILE_PATH, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Timestamp', 'Emozione_Vista', 'Posa_Vista', 'Confidenza_Audio', 'Azione_Eseguita'])

def write_log(emo, pose, conf_audio, action_msg):
    """
    Scrive una riga di log sul file CSV.
    :param emo: Emozione rilevata sul cane
    :param pose: Posa rilevata sul cane
    :param conf_audio: Confidenza del rilevamento audio del cane
    :param action_msg: Messaggio di feedback inviato al robot
    """
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
    try:
        with open(LOG_FILE_PATH, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, str(emo), str(pose), f"{conf_audio:.4f}", action_msg])
    except Exception as e:
        print(f"[Logging Error] {e}")

@dataclass
class CognitiveConfig:
    """
    Parametri di configurazione del motore cognitivo di Sensor Fusion.
    """
    soglia_base: float = 0.85
    soglia_vista: float = 0.50
    tempo_memoria: float = 10.0  
    messaggio_base: str = "Ciao cagnolino, ti vedo e ti sento benissimo!"
    target_audio_label: str = "dog"

class CognitiveEngine:
    """
    Motore decisionale asincrono che effettua la Sensor Fusion tra
    i flussi audio (Wav2Vec2) e video (YOLO/EfficientNet).
    """
    def __init__(self, config: CognitiveConfig):
        """
        Inizializza il motore cognitivo.
        :param config: Istanza contenente le soglie e i parametri decisionali.
        """
        self.config = config
        self.last_video_time: float = 0.0
        self.last_audio_time: float = 0.0

    async def evaluate_sensor_fusion(self) -> None:
        """
        Esegue il ciclo continuo di monitoraggio ed elaborazione delle predizioni sensoriali.
        Utilizza un'attesa event-driven e applica una soglia dinamica
        per facilitare il rilevamento dell'abbaio in presenza visiva del cane.
        """
        print(f"[Brain] 🧠 Avvio Cognitive Engine. Soglia Base: {self.config.soglia_base} | Soglia Vista: {self.config.soglia_vista} | TEMPO MEMORIA: {self.config.tempo_memoria}s")
        
        while True:
            try:
                # Attende la notifica di nuovi dati con timeout per la pulizia periodica
                await asyncio.wait_for(robot_state.data_ready_event.wait(), timeout=1.0)
                robot_state.data_ready_event.clear()
            except asyncio.TimeoutError:
                pass
            
            current_time = time.time()

            # Acquisizione protetta dallo stato condiviso
            async with robot_state.state_lock:
                audio = robot_state.last_audio_prediction.copy()
                video = robot_state.last_video_prediction.copy()
            
            audio_age = current_time - audio['time']
            video_age = current_time - video['time']
            
            if audio_age > self.config.tempo_memoria:
                audio['label'] = None
            if video_age > self.config.tempo_memoria:
                video['emotion'] = None

            if video['emotion'] is not None:
                self.last_video_time = current_time

            # Calcolo dei LED: Blu per solo video, Giallo per solo audio recente
            color = "white"
            seen_recently = (current_time - self.last_video_time) <= self.config.tempo_memoria
            heard_recently = audio['label'] == self.config.target_audio_label and audio['confidence'] >= self.config.soglia_vista 
            
            if seen_recently and not heard_recently:
                color = "blue"
            elif heard_recently and not seen_recently:
                color = "yellow"
                
            async with robot_state.state_lock:
                robot_state.led_color = color

            # Soglia dinamica: abbassata se il cane è stato visto di recente
            if seen_recently:
                soglia_attuale = self.config.soglia_vista
                contesto = "Agevolata (Cane in vista)"
            else:
                soglia_attuale = self.config.soglia_base
                contesto = "Severa (Nessun cane in vista)"

            if audio['label'] == self.config.target_audio_label and audio['confidence'] >= soglia_attuale and audio_age <= self.config.tempo_memoria:
                self.last_audio_time = current_time 
                async with robot_state.state_lock:
                    robot_state.last_audio_prediction['label'] = None 

            # Trigger dell'azione di fusion se entrambi i sensori coincidono nella finestra di memoria
            if seen_recently and (current_time - self.last_audio_time) <= self.config.tempo_memoria:
                await self._trigger_action(video, audio, soglia_attuale, contesto)

    async def _trigger_action(self, video: dict, audio: dict, soglia_usata: float, contesto: str) -> None:
        """
        Invia il comando di interazione al robot e aggiorna lo stato visivo/LED.
        :param video: Dizionario con le ultime predizioni video
        :param audio: Dizionario con le ultime predizioni audio
        :param soglia_usata: Valore della soglia audio usata nella decisione
        :param contesto: Descrizione testuale della modalità di soglia attuale
        """
        print(f"\n=======================================================")
        print(f" 🐶 [COMANDO NAO] FUSIONE SENSORIALE COMPLETATA!")
        print(f"    - Dinamica: Soglia Audio usata: {soglia_usata} [{contesto}]")
        print(f"    - Vista: {video['emotion']} | {video['pose']}")
        print(f"=======================================================\n")
        
        emo = video['emotion']
        pose = video['pose']
        
        if emo == 'Happy':
            msg = "Che bel cane felice che sei!"
        elif emo == 'Angry':
            msg = "Calmati, non essere arrabbiato."
        elif emo == 'Sad':
            msg = "Perché sei triste, piccolo cagnolino?"
        elif pose == 'Lie':
            msg = "Alzati pigrone, non dormire!"
        elif pose == 'Sit':
            msg = "Bravo cane, seduto e obbediente."
        else:
            msg = self.config.messaggio_base

        # Modifica atomica dello stato per propagare il comando ai moduli di rete
        async with robot_state.state_lock:
            robot_state.action_message = msg
            robot_state.trigger_action = True
            robot_state.led_color = "green"
        
        conf_audio_log = audio.get('confidence', 0.0)
        asyncio.create_task(asyncio.to_thread(write_log, emo, pose, conf_audio_log, msg))

        # Reset atomico dei sensori dopo l'avvenuta fusione sensoriale
        self.last_audio_time = 0.0
        self.last_video_time = 0.0
        async with robot_state.state_lock:
            robot_state.last_video_prediction['emotion'] = None
            robot_state.last_video_prediction['pose'] = None
            robot_state.last_video_prediction['coordinates'] = None

async def decision_maker():
    """
    Funzione d'ingresso per il loop del modulo Brain. Gestisce il caricamento
    delle configurazioni iniziali e l'auto-restart con backoff esponenziale in caso di crash.
    """
    init_csv_log()
    
    try:
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            config_json = json.load(f)
    except Exception as e:
        print(f"⚠️ [WARNING] Impossibile caricare config.json ({e}). Utilizzo parametri predefiniti.")
        config_json = {}
        
    config = CognitiveConfig()
    if 'cervello_cognitivo' in config_json:
        config.soglia_base = config_json['cervello_cognitivo'].get('soglia_audio_severa', 0.85)
        config.soglia_vista = config_json['cervello_cognitivo'].get('soglia_audio_agevolata', 0.50)
        config.tempo_memoria = config_json['cervello_cognitivo'].get('memoria_breve_termine_secondi', 10.0)
        
    if 'robot_fisico' in config_json:
        config.messaggio_base = config_json['robot_fisico'].get('messaggio_rilevamento', config.messaggio_base)

    config.target_audio_label = config_json.get('modelli_ai', {}).get('target_primario', config.target_audio_label)

    engine = CognitiveEngine(config)
    
    # Loop di auto-restart resiliente del modulo cerebrale
    restart_delay = 1.0
    MAX_RESTART_DELAY = 30.0

    while True:
        try:
            await engine.evaluate_sensor_fusion()
            break
        except asyncio.CancelledError:
            print("[Cervello] Spegnimento logica decisionale e pulizia memoria completata.")
            raise
        except Exception as e:
            import traceback
            print(f"\n[Brain] ❌ ERRORE CRITICO: {e}")
            traceback.print_exc()
            print(f"[Brain] 🔄 Riavvio del Cervello tra {restart_delay:.0f}s (backoff esponenziale)...")
            await asyncio.sleep(restart_delay)
            restart_delay = min(restart_delay * 2, MAX_RESTART_DELAY)
            engine = CognitiveEngine(config)
            print("[Brain] 🧠 Cervello riavviato con stato pulito.")