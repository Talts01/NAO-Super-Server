import cv2
import socket
import struct
import io
from PIL import Image

SERVER_IP = '127.0.0.1'
SERVER_PORT = 8080

def send_frame_to_server(frame, client_socket):
    """
    Comprime e invia il frame corrente al server.
    :param frame: Array numpy del frame video BGR (da OpenCV)
    :param client_socket: Socket TCP connesso
    :return: Stringa JSON contenente la risposta del server
    """
    try:
        buffer = io.BytesIO()
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        pil_image.save(buffer, 'JPEG')
        data = buffer.getvalue()

        client_socket.sendall(struct.pack("I", len(data)))
        client_socket.sendall(data)

        response_size_data = client_socket.recv(4)
        if response_size_data:
            response_size = struct.unpack("I", response_size_data)[0]
            response = client_socket.recv(response_size)
            return response.decode('utf-8')
            
        return None
        
    except Exception as e:
        print(f"Errore di invio: {e}")
        return None

if __name__ == '__main__':
    video_path = r'C:\Users\Walter\Desktop\video_dog.mp4' 
    cap = cv2.VideoCapture(video_path)
    print("Avvio trasmissione video di test al Super Server...")
    
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    
    try:
        client_socket.connect((SERVER_IP, SERVER_PORT))
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Video terminato.")
                break
                
            risposta = send_frame_to_server(frame, client_socket)
            if risposta:
                print(f"Server dice: {risposta}")
                
            cv2.imshow("Test Invio Video NAO", frame)
            
            if cv2.waitKey(50) & 0xFF == ord('q'):
                break
    except Exception as e:
        print(f"Errore di connessione globale: {e}")
    finally:
        client_socket.close()
        cap.release()
        cv2.destroyAllWindows()
