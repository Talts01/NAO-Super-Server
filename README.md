# 🤖 Super Server NAO: Multimodal Animal-Robot Interaction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Python 2.7](https://img.shields.io/badge/NAO_Python-2.7-yellow.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ONNX-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## 🎓 Contesto Accademico

> **Dati Ufficiali del Progetto Formativo**
> 
> *   **Tipologia:** Progetto Formativo e di Orientamento - Tirocinio Curriculare.
> *   **Ateneo:** Università degli Studi di Torino, Scuola di Scienze della Natura, Dipartimento di Informatica.
> *   **Tirocinante:** Walter Barucco (Matricola: 1124443).
> *   **Tutor Struttura Promotrice:** Prof. Rodolfo Carosi.
> *   **Tutor Struttura Ospitante:** Prof.ssa Cristina Gena.
> *   **Obiettivo del Tirocinio:** Sviluppo e integrazione di un'architettura software client-server per il robot umanoide NAO, volta all'Animal-Robot Interaction (ARI).
> *   **Periodo di Svolgimento:** Aprile 2026 - Luglio 2026.

---

Questo progetto implementa una sofisticata architettura distribuita basata sull'**offloading computazionale**, concepita per la ricerca all'avanguardia nel campo della *Human-Robot Interaction (HRI)* e *Animal-Robot Interaction (ARI)*.

Il sistema supera le limitazioni hardware intrinseche del robot sociale NAO disaccoppiando l'acquisizione sensoriale dall'elaborazione cognitiva:
- **Client (Robot NAO):** Un nodo leggero che si occupa unicamente di catturare i flussi audio/video e gestire l'interazione aptica, l'espressione visiva (LED RGB) e la sintesi vocale (TTS).
- **Super Server (PC AI):** Un potente server asincrono che riceve i dati via TCP e WebSocket, eseguendo inferenze complesse in *real-time* tramite reti neurali profonde (YOLO per la *Computer Vision*, Wav2Vec2 + MLP per l'analisi acustica) e governando un robusto algoritmo di **Sensor Fusion Multimodale**.

---

## 🛠️ Prerequisiti e Installazione

Data la natura asimmetrica dell'architettura, il progetto richiede l'impostazione di due ecosistemi isolati.

### 1. Ambiente Super Server (PC Desktop / Laptop)
L'elaborazione delle reti neurali esige un ambiente Python moderno.
*   **Motore:** Python 3.10 o superiore.
*   **Dipendenze Principali:** PyTorch, Ultralytics (YOLO), ONNX Runtime, OpenCV, Websockets.

È vivamente raccomandato l'uso di un ambiente virtuale (es. `conda` o `venv`):
```bash
pip install torch torchvision torchaudio ultralytics websockets opencv-python numpy Pillow onnx onnxruntime timm scikit-learn
```

### 2. Ambiente Client (Robot NAO)
Il sistema operativo del NAO (*Naoqi OS*) presenta vincoli di compatibilità ferrei, legati ai binari proprietari.
*   **Motore:** Esclusivamente **Python 2.7**.
*   **Dipendenze:** Libreria nativa `qi` di Aldebaran e pacchetto standard `websocket-client` (copiabile manualmente sul robot).
*   **Avvertenza:** Nessuna libreria di Intelligenza Artificiale (es. PyTorch) va installata a bordo del robot.

---

## ⚙️ Configurazione (`config.json`)

Tutte le costanti di routing e le variabili logico-cognitive sono centralizzate nel file `Server_NAO/config.json`. Questo costrutto permette ai ricercatori di calibrare il sistema *on-the-fly* durante gli esperimenti, senza alterare il codice sorgente.

**Parametri chiave configurabili:**
- `host_ip`, `porta_video_tcp`, `porta_audio_ws`: Regole di routing di rete tra Robot e Server.
- `cervello_cognitivo`: Imposta le soglie probabilistiche minime di tolleranza per le reti AI. Il parametro vitale `memoria_breve_termine_secondi` regola la *Staleness* (il decadimento temporale del ricordo sensoriale prima della Fusione).
- `audio`: Dimensionamento dinamico (in secondi) della finestra di ascolto (*Window Size*) per i Tensori ONNX.

---

## 🚀 Come Eseguire il Progetto (Step-by-Step)

### Fase 1: Avvio del Cervello Centrale (PC)
Accendere il PC Server e lanciare l'applicativo principale. Lo script aggrega in parallelo non-bloccante (tramite `asyncio`) il server Video TCP, il server Audio WebSocket e l'Albero Decisionale ("Cervello").
```bash
cd Server_NAO
python main_super_server.py
```
*Il server risulterà in ascolto, in attesa della connessione del Robot.*

### Fase 2: Avvio dei Sensori (Robot NAO)
Accedere alla *shell* del robot (es. tramite SSH) e lanciare i due moduli client. (Assicurarsi prima che l'`IP_SERVER` all'interno degli script punti correttamente alla macchina host della Fase 1).
```bash
# Inviare e avviare il modulo di visione:
python video_client.py 

# Inviare e avviare il modulo acustico:
python audio_client.py
```

### Fase 3: Esecuzione di Test (Senza Robot)
Qualora l'hardware fisico del NAO non fosse momentaneamente disponibile, la cartella `Client_NAO` contiene due sotto-ambienti per effettuare simulazioni di validazione algoritmica bypassando i vincoli di Naoqi OS. Entrambi gli ambienti dispongono di uno script PowerShell `avvia_test.ps1` per lanciare flussi audio e video in parallelo sul PC.

---

## 📊 Output e Logging Accademico

Il framework è stato meticolosamente ingegnerizzato per supportare la validazione empirica, permettendo l'estrazione di dati a supporto di tesi o pubblicazioni.
Tramite I/O asincrono su file, ogniqualvolta la *Sensor Fusion* collassa in un evento positivo, il server estrapola uno *snapshot* cognitivo, generando una riga nel file di tracking **`log_interazioni.csv`** (creato automaticamente nella root).

Il dataset persistente archivia:
1. **Timestamp:** Marcatura temporale assoluta millisecondica.
2. **Dati Multimodali:** La *Emozione* e la *Posa* dedotte dalla Computer Vision, unite alla probabilità continua della *Confidenza Audio*.
3. **Azione Eseguita:** Il costrutto testuale condizionale ("Context-Aware") inviato al TTS del robot.

---

## ⚠️ Note di Compatibilità (Pathing Windows vs UNIX)

L'architettura Server è intrinsecamente multi-piattaforma, appoggiandosi al modulo `pathlib` di Python per le risoluzioni interne. Tuttavia, qualora si inseriscano percorsi hardcoded per il testing locale dei video, si presti attenzione all'OS ospitante:
*   In ambiente **Windows**, al fine di prevenire conflitti sintattici con le sequenze di escape (es. `\n`), si ricordi l'uso di *raw strings*: `video = r"C:\Users\Walter\video.mp4"`.
*   Su piattaforme **macOS/Linux**, i percorsi seguono lo standard *forward slash*: `video = "/Users/Walter/video.mp4"`.