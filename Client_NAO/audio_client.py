# -*- coding: utf-8 -*-
import qi
import sys
import time
import json
from random import randint
import numpy as np
from websocket import create_connection, WebSocketConnectionClosedException

NAO_IP = "169.254.247.214"
NAO_PORT = 9559

SERVER_IP = "127.0.0.1"
SERVER_PORT = 8765

CLIENT_NAME = "GiuliaJsonAudio_" + str(randint(0, 100))
WS_TIMEOUT = 10

SAMPLE_RATE = 16000
CHANNELS = 1
DEINTERLEAVE = 0
SAMPLE_WIDTH_BYTES = 2

class NaoAudioStreamer(object):
    """
    Classe che gestisce lo streaming audio in tempo reale dal microfono del NAO.
    Invia i campioni acquisiti al Super Server tramite WebSocket ed esegue i comandi ricevuti.
    """
    def __init__(self, app, server_ip, server_port):
        """
        Inizializza lo streamer audio con la sessione qi e configura i parametri di connessione.
        :param app: Istanza qi.Application
        :param server_ip: IP del Super Server
        :param server_port: Porta WebSocket del Super Server
        """
        super(NaoAudioStreamer, self).__init__()
        self.session = app.session
        self.audio = self.session.service("ALAudioDevice")

        try:
            self.tts = self.session.service("ALTextToSpeech")
            try:
                self.tts.setLanguage("Italian")
            except Exception:
                pass
        except Exception:
            self.tts = None

        try:
            self.leds = self.session.service("ALLeds")
        except Exception:
            self.leds = None

        self.ws_url = "ws://{}:{}".format(server_ip, server_port)
        self.ws = None
        self.current_led_color = None
        self.frame_id = 0
        self.running = False

        self._connect_ws()

        if self.tts:
            try:
                msg = u"Sono connesso"
                if sys.version_info[0] == 2 and isinstance(msg, unicode):
                    msg = msg.encode("utf-8")
                self.tts.say(msg)
            except Exception:
                pass

    def _connect_ws(self):
        """
        Stabilisce la connessione WebSocket con il Super Server e avvia il thread di ascolto.
        """
        try:
            self.ws = create_connection(self.ws_url, timeout=WS_TIMEOUT)
            print("[WS] Connesso a {}".format(self.ws_url))
            
            import threading
            self.listen_thread = threading.Thread(target=self._listen_ws_loop)
            self.listen_thread.daemon = True
            self.listen_thread.start()
            
        except Exception as e:
            print("[WS] Connessione al Super Server fallita: {}".format(e))
            self.ws = None

    def _listen_ws_loop(self):
        """
        Loop infinito eseguito in un thread secondario per ricevere e gestire
        i messaggi in arrivo dal server (LED, comandi vocali).
        """
        while self.ws:
            try:
                msg = self.ws.recv()
                resp = json.loads(msg)

                led_color = resp.get("led_color", "white")
                if self.leds and led_color != self.current_led_color:
                    self.current_led_color = led_color
                    import threading
                    def update_leds(color):
                        try:
                            if color == "green": self.leds.fadeRGB("FaceLeds", 0.0, 1.0, 0.0, 0.2)
                            elif color == "yellow": self.leds.fadeRGB("FaceLeds", 1.0, 1.0, 0.0, 0.2)
                            elif color == "blue": self.leds.fadeRGB("FaceLeds", 0.0, 0.0, 1.0, 0.2)
                            else: self.leds.fadeRGB("FaceLeds", 1.0, 1.0, 1.0, 0.2)
                        except Exception as e:
                            print("[NAO LED] Errore: ", e)
                    threading.Thread(target=update_leds, args=(led_color,)).start()

                if resp.get("type") == "command" and resp.get("action") == "dog_detected":
                    print("\n🤖 [NAO] Ricevuto comando di Feedback Fisico dal Cervello!")
                    TestoDaDire = resp.get("message", "Bau bau!")
                    print("   [NAO] Frase Dinamica (Context-Aware): '{}'".format(TestoDaDire))
                    
                    if self.tts:
                        try:
                            if sys.version_info[0] == 2 and isinstance(TestoDaDire, unicode):
                                TestoDaDire = TestoDaDire.encode("utf-8")
                            self.tts.say(TestoDaDire)
                        except Exception as e:
                            print("[NAO] Errore vocale: ", e)

            except WebSocketConnectionClosedException:
                print("[WS] Connessione chiusa dal server.")
                self.ws = None
                break
            except Exception as e:
                print("[WS] Errore nel thread di ascolto: {}".format(e))
                self.ws = None
                break

    def _send_ws(self, obj):
        """
        Serializza e trasmette un pacchetto dati tramite la connessione WebSocket.
        :param obj: Oggetto (dizionario) da serializzare in JSON
        """
        if not self.ws:
            self._connect_ws()
            if not self.ws:
                return

        try:
            payload = json.dumps(obj)
            self.ws.send(payload)
        except Exception as e:
            print("[WS] Errore invio payload audio: {}".format(e))
            self.ws = None

    def start_streaming(self):
        """
        Configura e sottoscrive il client al modulo ALAudioDevice del robot NAO.
        Mantiene l'esecuzione dello streamer attiva.
        """
        self.running = True
        self.frame_id = 0

        self.audio.setClientPreferences(CLIENT_NAME, SAMPLE_RATE, CHANNELS, DEINTERLEAVE)
        self.audio.subscribe(CLIENT_NAME)

        print("[NAO] Streaming avviato: {} Hz, {} ch".format(SAMPLE_RATE, CHANNELS))

        try:
            while self.running:
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("\n[MAIN] CTRL+C")
            raise KeyboardInterrupt
        finally:
            self.stop_streaming()

    def stop_streaming(self):
        """
        Arresta l'acquisizione audio dal robot NAO e disconnette il WebSocket.
        """
        self.running = False
        try:
            self.audio.unsubscribe(CLIENT_NAME)
            print("[NAO] Streaming fermato")
        except Exception:
            pass

        if self.ws:
            try:
                self.ws.close()
                print("[WS] Chiuso")
            except Exception:
                pass
            self.ws = None

    def processRemote(self, nbOfChannels, nbOfSamplesByChannel, timeStamp, inputBuffer):
        """
        Funzione di callback nativa chiamata da ALAudioDevice per ciascun chunk registrato.
        Estrae i canali e trasmette i campioni via WebSocket.
        """
        self.frame_id += 1
        data = np.frombuffer(inputBuffer, dtype=np.int16)

        if nbOfChannels and nbOfChannels > 1:
            try:
                data = data.reshape(nbOfSamplesByChannel, nbOfChannels)[:, 0]
            except Exception as e:
                print("[CB] reshape error:", e)

        payload = {
            "sr": SAMPLE_RATE,
            "ch": int(nbOfChannels) if nbOfChannels else CHANNELS,
            "sw": SAMPLE_WIDTH_BYTES,
            "frame_id": int(self.frame_id),
            "data": data.tolist()
        }
        self._send_ws(payload)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Client Audio NAO per Super Server")
    parser.add_argument('--nao-ip', type=str, default=NAO_IP, help='IP del robot NAO')
    parser.add_argument('--nao-port', type=int, default=NAO_PORT, help='Porta NAOqi')
    parser.add_argument('--server-ip', type=str, default=SERVER_IP, help='IP del Super Server')
    parser.add_argument('--server-port', type=int, default=SERVER_PORT, help='Porta WebSocket del Super Server')
    args = parser.parse_args()

    NAO_IP = args.nao_ip
    NAO_PORT = args.nao_port
    SERVER_IP = args.server_ip
    SERVER_PORT = args.server_port

    while True:
        try:
            print("\nInizializzazione servizi Audio NAO...")
            app = qi.Application([
                CLIENT_NAME,
                "--qi-url=tcp://{}:{}".format(NAO_IP, NAO_PORT),
                "--qi-listen-url=tcp://0.0.0.0:0"
            ])
            app.start()

            mod = NaoAudioStreamer(app, SERVER_IP, SERVER_PORT)
            app.session.registerService(CLIENT_NAME, mod)
            print("[QI] Service registered as '{}'".format(CLIENT_NAME))

            mod.start_streaming()

        except KeyboardInterrupt:
            print("\n[MAIN] Uscita manuale (CTRL+C). Spegnimento...")
            sys.exit(0)
        except RuntimeError:
            print("Impossibile connettersi al Naoqi a {}:{}. Ritento tra 3 secondi...".format(NAO_IP, NAO_PORT))
            time.sleep(3)
        except Exception as e:
            print("ERRORE CRITICO AUDIO: {}. Ritento tra 3 secondi...".format(e))
            time.sleep(3)
        finally:
            try:
                app.session.unregisterService(CLIENT_NAME)
            except Exception:
                pass