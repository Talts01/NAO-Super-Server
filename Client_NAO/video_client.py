import json
import socket
import struct
import io
import cv2
import numpy as np
from PIL import Image
import qi
from naoqi import ALProxy
import vision_definitions
import time
import os

_DEFAULT_SERVER_IP = '127.0.0.1'
_DEFAULT_SERVER_PORT = 8080
_DEFAULT_NAO_IP = 'nao01.local'
_DEFAULT_NAO_PORT = 9559

CHUNK = 65536

def connect_to_nao():
    """
    Stabilisce la connessione con il servizio ALVideoDevice di NAOqi e sottoscrive il client.
    :return: Tupla contenente (ID_client_video, servizio_video_device)
    """
    try:
        session = qi.Session()
        session.connect('tcp://' + NAO_IP + ':' + str(NAO_PORT))

        video_service = session.service('ALVideoDevice')
        if not video_service:
            print("Errore: Servizio ALVideoDevice non disponibile.")
            return None

        resolution = vision_definitions.kQQVGA
        color_space = vision_definitions.kRGBColorSpace
        fps = 10

        video_client = video_service.subscribeCamera("python_GVM", 0, resolution, color_space, fps)
        return video_client, video_service

    except Exception as e:
        print("Errore nella connessione o nella registrazione del video: {}".format(e))
        return None, None

def get_nao_frame(video_client, video_service):
    """
    Acquisisce un singolo frame video grezzo (non compresso) dalla telecamera del NAO.
    :param video_client: ID del client video registrato
    :param video_service: Servizio ALVideoDevice di NAOqi
    :return: Array numpy del frame o None
    """
    try:
        nao_image = video_service.getImageRemote(video_client)
        if nao_image:
            width, height = nao_image[0], nao_image[1]
            image_data = nao_image[6]
            frame = np.frombuffer(image_data, dtype=np.uint8).reshape((height, width, 3))
            return frame
    except Exception as e:
        print("Errore durante l'acquisizione del frame da NAO: {}".format(e))
        return None

def _recv_exact(sock, n):
    """
    Legge esattamente n byte da uno stream socket TCP per garantire l'atomicità dei messaggi.
    :param sock: Socket di connessione TCP attivo
    :param n: Numero esatto di byte da leggere
    :return: Stringa di byte letti
    """
    data = bytearray()
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("Socket chiuso prima della fine del messaggio.")
        data.extend(chunk)
    return bytes(data)

def send_frame_to_server(frame, client_socket):
    """
    Comprime e invia il frame video corrente al Super Server tramite TCP.
    :param frame: Array numpy del frame in formato RGB
    :param client_socket: Socket TCP connesso al server
    :return: Risposta testuale decodificata (JSON) dal server o None
    """
    try:
        buffer = io.BytesIO()
        pil_image = Image.fromarray(frame)
        pil_image.save(buffer, 'JPEG', quality=60)
        data = buffer.getvalue()

        client_socket.sendall(struct.pack("I", len(data)))
        client_socket.sendall(data)

        response_size_data = _recv_exact(client_socket, 4)
        response_size = struct.unpack("I", response_size_data)[0]
        response = _recv_exact(client_socket, response_size)

        return response.decode('utf-8')

    except Exception as e:
        return None

def nao_move_head(coordinates, video_service, img_width=None, img_height=None):
    """
    Calcola e imposta gli angoli Yaw e Pitch della testa del NAO per tracciare il cane rilevato.
    :param coordinates: Lista delle coordinate [x1, y1, x2, y2] del cane
    :param video_service: Servizio ALVideoDevice
    :param img_width: Larghezza dell'immagine (opzionale)
    :param img_height: Altezza dell'immagine (opzionale)
    """
    try:
        motion = ALProxy("ALMotion", NAO_IP, NAO_PORT)

        if img_width is None or img_height is None:
            resolution = video_service.getParameter("current_resolution")
            img_width = resolution[0]
            img_height = resolution[1]

        x1, y1, x2, y2 = coordinates
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        norm_x = center_x / img_width
        norm_y = center_y / img_height

        yaw = (norm_x - 0.5) * 2
        pitch = (0.5 - norm_y) * 2

        max_yaw, max_pitch = 1.0, 0.5
        yaw = max(-max_yaw, min(yaw, max_yaw))
        pitch = max(-max_pitch, min(pitch, max_pitch))

        motion.setAngles(["HeadYaw", "HeadPitch"], [yaw, pitch], 0.2)
    except Exception as e:
        print(e)

def main_nao_client():
    """
    Loop principale resiliente per il recupero ed invio delle immagini dal NAO al Super Server.
    """
    while True:
        client_socket = None
        try:
            print("\nTentativo di connessione a NAO e al Super Server...")
            video_client, video_service = connect_to_nao()
            if video_client is None:
                print("Impossibile connettersi a NAO. Ritento tra 3 secondi...")
                time.sleep(3)
                continue

            client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client_socket.connect((SERVER_IP, SERVER_PORT))
            print("Connesso a NAO e Server. Acquisizione e stream continuo avviati.")
            
            while True:
                start_time = time.time()
                frame = get_nao_frame(video_client, video_service)
                if frame is not None:
                    response = send_frame_to_server(frame, client_socket)
                    if response is None:
                        print("Connessione col Super Server persa. Riconnessione in corso...")
                        break
                    
                    elapsed_time = time.time() - start_time
                    if elapsed_time > 0.3:
                        for _ in range(2):
                            get_nao_frame(video_client, video_service)
                            
                    response_data = json.loads(response)
                    if not (response_data.get("emotion") is None and response_data.get("position") is None and response_data.get("coordinates") is None):
                        coord = response_data.get("coordinates")
                        nao_move_head(coord, video_service)
                        print("Vista: Cane rilevato ({}, {})".format(response_data.get("emotion"), response_data.get("position")))
                else:
                    print("Errore durante l'acquisizione del frame.")
                    break

                time.sleep(0.3)

        except KeyboardInterrupt:
            print("Interrotto manualmente dall'utente.")
            break
        except Exception as e:
            print("ERRORE INASPETTATO: Dettagli: {}".format(e))
            print("Ritentando la connessione tra 3 secondi...")
            time.sleep(3)
        finally:
            if client_socket is not None:
                try:
                    client_socket.close()
                except Exception:
                    pass
            try:
                if 'video_client' in locals() and video_client:
                    video_service.unsubscribe(video_client)
            except Exception:
                pass
            print("Disconnesso temporaneamente da NAO e dal Server.")

def main_video(video):
    """
    Invia un file video locale frame per frame al Super Server per scopi di debug.
    :param video: Percorso o URL del file video locale da riprodurre
    """
    cap = cv2.VideoCapture(video)
    client_socket = None
    try:
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_socket.connect((SERVER_IP, SERVER_PORT))
        
        while True:
            start_time = time.time()
            ret, frame = cap.read()
            if not ret:
                print("EOS")
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            response = send_frame_to_server(frame_rgb, client_socket)
            
            if response is None:
                print("Connessione col server persa")
                break
            
            elapsed_time = time.time() - start_time
            if elapsed_time > 0.1:
                frames_to_skip = int(elapsed_time / 0.033)
                for _ in range(frames_to_skip):
                    cap.grab()
                    
            print("Response from server: {}".format(response))

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except Exception as e:
        print("Errore connessione video locale: {}".format(e))
    finally:
        if client_socket:
            client_socket.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Avvia il client Video per NAO o un test locale.")
    parser.add_argument('--video', type=str, help='Percorso del file video locale per test', default=None)
    parser.add_argument('--nao', action='store_true', help='Avvia la connessione nativa col robot fisico')
    parser.add_argument('--server-ip', type=str, default=_DEFAULT_SERVER_IP, help='IP del Super Server')
    parser.add_argument('--server-port', type=int, default=_DEFAULT_SERVER_PORT, help='Porta TCP del Super Server')
    parser.add_argument('--nao-ip', type=str, default=_DEFAULT_NAO_IP, help='IP del robot NAO')
    parser.add_argument('--nao-port', type=int, default=_DEFAULT_NAO_PORT, help='Porta NAOqi del robot')
    args = parser.parse_args()

    SERVER_IP = args.server_ip
    SERVER_PORT = args.server_port
    NAO_IP = args.nao_ip
    NAO_PORT = args.nao_port
    
    if args.nao:
        main_nao_client()
    elif args.video:
        main_video(args.video)
    else:
        print("Parametri mancanti.\nUso: python video_client.py --nao (per robot) oppure --video <path_al_file.mp4> (per test)")
        print("Opzioni rete: --server-ip <IP> --server-port <PORTA> --nao-ip <IP> --nao-port <PORTA>")