import asyncio
import json
import struct
import io
import cv2
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO
from torchvision import transforms
from pathlib import Path
import onnxruntime as ort

from Super_Server.video.HeaderClassification.emotion_classifier import EmotionDog
from Super_Server.video.HeaderClassification.pose_classifier import PoseClassifier
from Super_Server.shared_state import robot_state 

BASE_DIR = Path(__file__).parent
YOLO_MODEL_PATH = BASE_DIR / "yolo11n.onnx" 
EMOTION_MODEL_PATH = BASE_DIR / "HeaderClassification" / "modelEmotion.onnx"
POSE_MODEL_PATH = BASE_DIR / "HeaderClassification" / "modelPose.onnx"

CONFIG_PATH = BASE_DIR / ".." / ".." / "config.json"
try:
    with open(str(CONFIG_PATH), 'r', encoding='utf-8') as f:
        config_data = json.load(f)
except Exception:
    config_data = {}

yolo_task = config_data.get("modelli_ai", {}).get("yolo_task", "detect")
TARGET_PRIMARIO = config_data.get("modelli_ai", {}).get("target_primario", "dog")
SOGLIA_VISIONE = round(config_data.get("cervello_cognitivo", {}).get("soglia_visione_minima", 0.65) * 100)

print("[Video] Inizializzazione modelli YOLO (PyTorch/ONNX), Emotion e Pose (ONNX)...")
device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

yolo_model = YOLO(str(YOLO_MODEL_PATH), task=yolo_task)
emotion_session = ort.InferenceSession(str(EMOTION_MODEL_PATH))
pose_session = ort.InferenceSession(str(POSE_MODEL_PATH))

labels_emotion = {0: "Angry", 1: "Eat", 2: "Happy", 3: "Relaxed", 4: "Sad", 5: "Sleep"}
labels_pose = {0: "Lie", 1: "Sit", 2: "Stand"}
coco_classes = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "TV", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def classify_emotion(img):
    """
    Esegue la classificazione dell'emozione del cane a partire dall'immagine passata come tensore.
    :param img: Tensore PyTorch pre-processato dell'immagine del cane
    :return: Tupla contenente (etichetta_emozione, confidenza_in_percentuale)
    """
    ort_inputs = {"input": img.cpu().numpy()}
    ort_outs = emotion_session.run(None, ort_inputs)
    output = torch.tensor(ort_outs[0])
    probabilities = torch.softmax(output, dim=1)
    confidence, predicted = torch.max(probabilities, 1)
    return labels_emotion[predicted.item()], confidence.item() * 100

def pose_classify(img):
    """
    Esegue la classificazione della posa del cane a partire dall'immagine passata come tensore.
    :param img: Tensore PyTorch pre-processato dell'immagine del cane
    :return: Tupla contenente (etichetta_posa, confidenza_in_percentuale)
    """
    ort_inputs = {"input": img.cpu().numpy()}
    ort_outs = pose_session.run(None, ort_inputs)
    output = torch.tensor(ort_outs[0])
    probabilities = torch.softmax(output, dim=1)
    confidence, predicted = torch.max(probabilities, 1)
    return labels_pose[predicted.item()], confidence.item() * 100

def process_frame(frame):
    """
    Elabora un singolo frame video tramite la pipeline di computer vision.
    Esegue YOLO per rilevare il cane, ritaglia la bounding box ed esegue i classificatori
    ausiliari per l'identificazione di emozione e posa.
    Questa funzione viene eseguita all'interno di un thread pool per prevenire il blocco del main loop.
    :param frame: Array numpy del frame in formato RGB
    :return: Stringa JSON contenente emozione, posa e coordinate del rilevamento
    """
    # YOLO necessita del formato BGR standard in numpy
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    result = yolo_model.predict(frame_bgr, verbose=False)

    data = {"emotion": None, "position": None, "coordinates": None}

    for detection in result[0].boxes.data:
        x1, y1, x2, y2, score, class_id = detection.tolist()
        label = coco_classes[int(class_id)]

        if label == TARGET_PRIMARIO:
            h, w, _ = frame.shape
            x1_c = max(0, int(x1))
            y1_c = max(0, int(y1))
            x2_c = min(w, int(x2))
            y2_c = min(h, int(y2))
            
            crop = frame[y1_c:y2_c, x1_c:x2_c]
            if crop.size == 0:
                continue
                
            pil_image = Image.fromarray(crop)
            image = transform(pil_image).unsqueeze(0).to(device)
            emotion, confidence_emotion = classify_emotion(image)
            position, confidence_pose = pose_classify(image)
            
            soglia_emo = SOGLIA_VISIONE + 1
            if confidence_emotion < soglia_emo and confidence_pose < SOGLIA_VISIONE:
                data = {"emotion": None, "position": None, "coordinates": [x1, y1, x2, y2]}
            elif confidence_emotion < soglia_emo:
                data = {"emotion": None, "position": position, "coordinates": [x1, y1, x2, y2]}
            elif confidence_pose < SOGLIA_VISIONE:
                data = {"emotion": emotion, "position": None, "coordinates": [x1, y1, x2, y2]}
            else:
                data = {"emotion": emotion, "position": position, "coordinates": [x1, y1, x2, y2]}
            
            return json.dumps(data)

    return json.dumps(data)

async def handle_video_client(reader, writer):
    """
    Gestisce la connessione TCP proveniente dal client video del robot NAO.
    Legge la dimensione del frame, i byte dell'immagine ed esegue l'elaborazione del frame.
    :param reader: Stream reader asincrono per la lettura
    :param writer: Stream writer asincrono per la risposta
    """
    addr = writer.get_extra_info('peername')
    print(f"[Video] Connessione accettata da {addr}")
    import traceback
    
    try:
        while True:
            try:
                size_data = await reader.readexactly(4)
                frame_size = struct.unpack("I", size_data)[0]

                frame_data = await reader.readexactly(frame_size)
                frame = Image.open(io.BytesIO(frame_data))
                frame = np.array(frame)

                result_json = await asyncio.to_thread(process_frame, frame)
                result_data = json.loads(result_json)

                if result_data["coordinates"] is not None:
                    async with robot_state.state_lock:
                        robot_state.update_video(result_data["emotion"], result_data["position"], result_data["coordinates"])
                    robot_state.data_ready_event.set()

                result_bytes = result_json.encode('utf-8')
                try:
                    writer.write(struct.pack("I", len(result_bytes)))
                    writer.write(result_bytes)
                    await writer.drain() 
                except (ConnectionResetError, BrokenPipeError):
                    print(f"[Video] Client {addr} disconnesso durante l'invio. Chiusura gracefully.")
                    break

            except asyncio.IncompleteReadError:
                print(f"[Video] Client {addr} disconnesso regolarmente.")
                break
            except (ConnectionResetError, BrokenPipeError):
                print(f"[Video] Client {addr} ha interrotto la connessione improvvisamente. Chiusura gracefully.")
                break
            except Exception as e:
                print(f"\n[Video] ❌ ERRORE CRITICO nell'elaborazione del frame:")
                traceback.print_exc()
                print("--------------------------------------------------\n")
                
                empty_response = json.dumps({"emotion": None, "position": None, "coordinates": None})
                res_bytes = empty_response.encode('utf-8')
                try:
                    writer.write(struct.pack("I", len(res_bytes)))
                    writer.write(res_bytes)
                    await writer.drain()
                except (ConnectionResetError, BrokenPipeError):
                    print(f"[Video] Client {addr} disconnesso durante il recupero errori. Chiusura gracefully.")
                    break

    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except (ConnectionResetError, BrokenPipeError, OSError):
            print(f"[Video] Socket di {addr} già terminato dall'OS (Chiusura silente).")
        except Exception as e:
            print(f"[Video] Errore imprevisto durante la chiusura del socket: {e}")

async def video_tcp_server(host='0.0.0.0', port=8080):
    """
    Inizializza e avvia il server TCP asincrono per lo streaming video.
    :param host: Indirizzo IP del server
    :param port: Porta TCP del server
    """
    try:
        server = await asyncio.start_server(handle_video_client, host, port)
        print(f"[Video] Server in ascolto su tcp://{host}:{port}")
        async with server:
            await server.serve_forever()
    except asyncio.CancelledError:
        print(f"[Video] Spegnimento server TCP completato. Porta {port} liberata.")
        raise