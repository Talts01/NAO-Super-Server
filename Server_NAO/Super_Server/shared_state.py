import time
import asyncio

class RobotState:
    """
    Classe che gestisce lo stato condiviso e sincronizzato del robot NAO.
    Mantiene le ultime predizioni dei sensori audio e video ed espone
    i meccanismi di locking ed eventi per il coordinamento asincrono.
    """
    def __init__(self):
        self.last_audio_prediction = {"label": None, "confidence": 0.0, "time": 0.0}
        self.last_video_prediction = {"emotion": None, "pose": None, "coordinates": None, "time": 0.0}
        self.trigger_action = False
        self.action_message = ""
        self.led_color = "white"
        self.state_lock = None
        self.data_ready_event = None

    async def init_async(self):
        """
        Inizializza i meccanismi di sincronizzazione agganciandoli al corretto event loop.
        """
        if self.state_lock is None:
            self.state_lock = asyncio.Lock()
        if self.data_ready_event is None:
            self.data_ready_event = asyncio.Event()

    def update_audio(self, label, conf):
        """
        Aggiorna lo stato relativo all'ultima classificazione audio ricevuta.
        :param label: Etichetta della predizione (es. 'dog')
        :param conf: Confidenza della predizione (da 0.0 a 1.0)
        """
        self.last_audio_prediction = {"label": label, "confidence": conf, "time": time.time()}
        
    def update_video(self, emotion, pose, coords):
        """
        Aggiorna lo stato relativo all'ultima classificazione video ricevuta.
        :param emotion: Emozione rilevata sul cane
        :param pose: Posa rilevata sul cane
        :param coords: Coordinate del rettangolo di rilevamento (bounding box)
        """
        self.last_video_prediction = {"emotion": emotion, "pose": pose, "coordinates": coords, "time": time.time()}

robot_state = RobotState()