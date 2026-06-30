import cv2
import socket
import struct
import io
import json
from PIL import Image
import time

def _recv_exact(sock, n: int) -> bytes:
    """
    Legge esattamente n byte dallo stream TCP per garantire pacchetti completi.
    :param sock: Socket TCP attivo
    :param n: Numero di byte attesi
    :return: Stringa di byte
    """
    data = bytearray()
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("Socket chiuso prima della fine del messaggio.")
        data.extend(chunk)
    return bytes(data)

SERVER_IP = '127.0.0.1'
SERVER_PORT = 8080
CAMERA_URL = 1 

def main():
    """
    Acquisisce i fotogrammi dalla webcam locale o camera virtuale e li invia
    in tempo reale al Super Server tramite connessione TCP persistente.
    """
    print(f"Tentativo di connessione alla telecamera: {CAMERA_URL}")
    
    cap = cv2.VideoCapture(CAMERA_URL + cv2.CAP_MSMF)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    
    if not cap.isOpened():
        print("❌ ERRORE: Impossibile collegarsi alla telecamera.")
        return
        
    print("✅ Connesso alla telecamera! Connessione al server in corso...")

    try:
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_socket.connect((SERVER_IP, SERVER_PORT))
        print("✅ Connessione TCP stabilita col Server!")
    except Exception as e:
        print(f"❌ Errore di connessione al server: {e}")
        return

    print("🚀 Avvio streaming in tempo reale...")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Errore: frame non letto.")
                break
            
            cv2.imshow("Debug Telecamera (Premi 'q' per chiudere)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
            buffer = io.BytesIO()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            pil_image.save(buffer, 'JPEG', quality=70) 
            data = buffer.getvalue()

            client_socket.sendall(struct.pack("I", len(data)))
            client_socket.sendall(data)

            response_size_data = _recv_exact(client_socket, 4)
            if not response_size_data:
                break
                
            response_size = struct.unpack("I", response_size_data)[0]
            response = _recv_exact(client_socket, response_size).decode('utf-8')
            
            res_data = json.loads(response)
            
            if res_data.get("coordinates") is not None:
                print(f"🐶 VEDO IL CANE: Emozione {res_data.get('emotion')} | Posa {res_data.get('position')}")
            else:
                print("👀 Analisi in corso... (Nessun cane in vista)")
                
            time.sleep(0.3)
            
    except KeyboardInterrupt:
        print("\n🛑 Streaming interrotto dall'utente.")
    except Exception as e:
        print(f"\n❌ Errore durante lo streaming: {e}")
    finally:
        client_socket.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()