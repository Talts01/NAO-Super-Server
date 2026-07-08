# Documentazione dell'Architettura Software: Super Server NAO

Questo documento descrive in dettaglio l'architettura software del **Super Server NAO** (denominato anche *Server_NAO*), sviluppato come parte del progetto di tesi in robotica. L'obiettivo primario di questo sottosistema è quello di fungere da motore di calcolo centralizzato ad alte prestazioni (offloading computazionale) per il robot fisico NAO, sollevandolo dall'onere di eseguire modelli di deep learning e algoritmi di fusione sensoriale localmente sulla sua CPU limitata.

La comunicazione avviene tramite protocolli di rete standardizzati: un socket TCP ad alta velocità dedicato alla ricezione del flusso video e una connessione WebSocket bidirezionale a bassa latenza per la ricezione dello stream audio continuo e l'invio dei comandi fisici di risposta.

---

## Indice dei Moduli Analizzati
1. [config.json (Registro di Configurazione Centralizzato)](#1-configjson-registro-di-configurazione-centralizzato)
2. [shared_state.py (Memoria e Sincronizzazione Condivisa)](#2-shared_statepy-memoria-e-sincronizzazione-condivisa)
3. [video_module.py (Sottosistema di Percezione Visiva)](#3-video_modulepy-sottosistema-di-percezione-visiva)
4. [audio_module.py (Sottosistema di Percezione Uditiva)](#4-audio_modulepy-sottosistema-di-percezione-uditiva)
5. [brain_module.py (Motore Decisionale e Sensor Fusion)](#5-brain_modulepy-motore-decisionale-e-sensor-fusion)
6. [main_super_server.py (Coordinatore del Ciclo di Vita)](#6-main_super_serverpy-coordinatore-del-ciclo-di-vita)

---

## 1. config.json (Registro di Configurazione Centralizzato)

### Scopo del Modulo
Il file `config.json` funge da **registro di configurazione statico e centralizzato** dell'intero ecosistema del Super Server. Il suo ruolo nell'architettura complessiva è assimilabile a quello di un DNA di sistema: contiene tutte le costanti fisiche, i parametri di rete, le soglie dei modelli di intelligenza artificiale, le definizioni dei buffer audio e le stringhe dei messaggi che governano l'interazione del robot. L'utilizzo di un file JSON centralizzato permette di modificare il comportamento operativo del server (ad esempio, abbassando la sensibilità dei sensori o cambiando le porte di rete) senza dover ricompilare il codice o interrompere la logica applicativa scritta in Python, migliorando significativamente la manutenibilità del software.

### Analisi Discorsiva della Struttura e dei Parametri
Il file presenta una struttura gerarchica suddivisa in sei macro-sezioni logiche:

*   **`sistema`**: Gestisce i metadati generali dell'applicazione.
    *   `nome_progetto`: Definisce il nome formale del sistema ("Super Server NAO").
    *   `versione`: Indica la release software corrente ("1.0").
    *   `debug_mode`: Un flag booleano (`true`/`false`) che, se abilitato, istruisce i vari moduli a stampare log dettagliati a console per agevolare il monitoraggio e il debugging.
*   **`rete`**: Configura l'interfaccia di comunicazione socket.
    *   `host_ip`: Impostato su `"0.0.0.0"` per indicare al sistema operativo di accettare connessioni in ingresso su qualsiasi scheda di rete fisica o virtuale configurata sull'host.
    *   `porta_video_tcp`: Porta dedicata (`8080`) per l'ascolto del server TCP visivo.
    *   `porta_audio_ws`: Porta dedicata (`8765`) per il canale WebSocket bidirezionale.
    *   `timeout_connessione_secondi`: Il tempo massimo di inattività (5.0 secondi) oltre il quale una connessione orfana viene chiusa.
*   **`modelli_ai`**: Parametri dei modelli di intelligenza artificiale.
    *   `yolo_task`: Specifica l'operazione richiesta a YOLO (in questo caso, `"detect"`).
    *   `target_primario`: L'etichetta del soggetto d'interesse (in questo caso, `"dog"`). Tutti i moduli di percezione e fusione filtreranno i dati basandosi su questa stringa.
    *   `audio_sample_rate_hz`: Definisce la frequenza di campionamento dell'audio attesa a 16000 Hz, valore standard richiesto per l'estrazione degli embedding con modelli acustici quali Wav2Vec2.
*   **`audio`**: Configurazione temporale della cattura acustica.
    *   `window_size_secondi`: Dimensione della finestra temporale analizzata per ogni inferenza (5.0 secondi).
    *   `buffer_size_secondi`: Dimensione massima (60.0 secondi) del buffer audio circolare all'interno del quale vengono accumulati i dati.
*   **`cervello_cognitivo`**: Definisce i parametri per l'algoritmo decisionale.
    *   `soglia_audio_severa`: Soglia di confidenza acustica rigorosa (`0.85`) applicata quando il cane non è visibile.
    *   `soglia_audio_agevolata`: Soglia ridotta (`0.50`) usata quando il cane è presente nel campo visivo.
    *   `soglia_visione_minima`: Confidenza minima (`0.65`) necessaria per convalidare il rilevamento del cane tramite YOLO.
    *   `memoria_breve_termine_secondi`: Finestra temporale di decadimento (`3.0` secondi in configurazione, estesa a `10.0` nel codice) per ritenere "recente" un evento sensoriale.
*   **`robot_fisico`**: Impostazioni relative all'attuazione fisica del robot NAO.
    *   `abilita_feedback_vocale`: Flag booleano per abilitare o disabilitare la sintesi vocale del robot.
    *   `messaggio_rilevamento`: Frase di default inviata al robot qualora non si applichino casistiche particolari.

### Interazioni
Questo modulo non contiene codice attivo, ma viene letto in fase di avvio da quasi tutti i moduli del sistema:
*   `main_super_server.py` ne estrae i parametri di binding IP e le porte di rete.
*   `video_module.py` vi accede per determinare la soglia di visione minima e il target primario.
*   `audio_module.py` legge i tempi delle finestre e la frequenza di campionamento.
*   `brain_module.py` ne estrae le soglie dinamiche e le memorie a breve termine per istanziare le regole di Sensor Fusion.

---

## 2. shared_state.py (Memoria e Sincronizzazione Condivisa)

### Scopo del Modulo
Il modulo `shared_state.py` rappresenta il **cuore della memoria condivisa e della sincronizzazione thread-safe** dell'applicazione. Poiché il Super Server è strutturato su base concorrente asincrona e i flussi di input (video e audio) giungono in parallelo da socket e porte differenti, questo modulo ha lo scopo di centralizzare in un'unica istanza sicura lo stato istantaneo del robot e dell'ambiente circostante. Esso permette lo scambio di informazioni tra i server di rete e il motore decisionale, impedendo conflitti di memoria (race conditions) e coordinando i tempi di esecuzione tramite eventi asincroni.

### Analisi Discorsiva delle Classi e Funzioni

#### Classe `RobotState`
La classe `RobotState` incapsula tutte le informazioni dinamiche del robot e della sessione.

##### Metodo `__init__(self)`
Il costruttore definisce i membri dello stato e ne prepara la struttura dati:
*   `self.last_audio_prediction`: Un dizionario che memorizza l'etichetta del suono rilevato (`label`), la confidenza della predizione (`confidence`) e il timestamp epoch di sistema in cui il dato è stato registrato (`time`).
*   `self.last_video_prediction`: Un dizionario speculare per il video, contenente l'emozione del cane (`emotion`), la posa (`pose`), le coordinate normalizzate della bounding box (`coordinates`) e il timestamp (`time`).
*   `self.trigger_action`: Variabile booleana che segnala ai moduli di rete se è stata calcolata una reazione motoria/vocale da spedire al NAO.
*   `self.action_message`: Memorizza la stringa di testo contenente il messaggio vocale che il robot dovrà pronunciare.
*   `self.led_color`: Memorizza il colore dei LED (es. `"blue"`, `"yellow"`, `"green"`, `"white"`) che il robot dovrà assumere.
*   `self.state_lock` e `self.data_ready_event`: Inizializzati inizialmente a `None`. Verranno agganciati all'event loop in un secondo momento.

##### Metodo `init_async(self)`
In Python, gli oggetti di sincronizzazione asincrona come `asyncio.Lock()` e `asyncio.Event()` devono essere legati allo stesso Event Loop attivo in cui girano i task. Per questa ragione, l'inizializzazione non può avvenire in modo sincrono nel costruttore. `init_async()` è una funzione asincrona creata appositamente per istanziare:
*   `self.state_lock`: Un mutex (`asyncio.Lock`) che consente l'accesso in mutua esclusione allo stato. Quando un task (es. il modulo video) sta aggiornando lo stato, il lock garantisce che nessun altro task (es. il cervello) legga dati parziali o corrotti.
*   `self.data_ready_event`: Un evento asincrono (`asyncio.Event`). Funge da semaforo di notifica: non appena un sensore aggiorna i dati dello stato, l'evento viene attivato (`set()`), risvegliando istantaneamente il modulo decisionale che era in attesa passiva di elaborazione.

##### Metodo `update_audio(self, label, conf)`
Questa funzione accetta in input l'etichetta predetta `label` (ad esempio, `"dog"`) e il livello di confidenza `conf` (un float da `0.0` a `1.0`). Il metodo memorizza tali valori in `last_audio_prediction` e vi associa il timestamp di sistema corrente `time.time()`.

##### Metodo `update_video(self, emotion, pose, coords)`
Questa funzione aggiorna lo stato visivo registrando l'emozione rilevata sul cane (`emotion`), la sua posa corporea (`pose`) e le coordinate della bounding box (`coords`). Anch'essa registra il timestamp esatto tramite `time.time()`.

#### Istanza Globale `robot_state`
Alla fine del file viene istanziata un'unica variabile globale:
```python
robot_state = RobotState()
```
Questo realizza di fatto il pattern **Singleton**. Qualsiasi modulo importi `robot_state` accederà alla medesima area di memoria fisica, consentendo una comunicazione diretta e centralizzata.

### Interazioni
Il modulo `shared_state.py` è il crocevia di tutte le interazioni del server:
1.  **Input Video (`video_module.py`)**: Acquisisce il lock, invoca `update_video` per registrare i dati di YOLO e ONNX, rilascia il lock e chiama `data_ready_event.set()`.
2.  **Input Audio (`audio_module.py`)**: Acquisisce il lock, invoca `update_audio`, rilascia il lock, chiama `data_ready_event.set()`. Legge inoltre lo stato di `trigger_action` e `action_message` per trasmettere i comandi fisici via WebSocket al NAO.
3.  **Processore Cognitivo (`brain_module.py`)**: Attende l'evento `data_ready_event`, acquisisce `state_lock`, effettua una copia locale delle predizioni per svolgere la fusione sensoriale, aggiorna i LED o i messaggi di azione (impostando `trigger_action` a `True`) e pulisce lo stato.

---

## 3. video_module.py (Sottosistema di Percezione Visiva)

### Scopo del Modulo
Il modulo `video_module.py` gestisce il **sottosistema di percezione visiva** del robot. Esso implementa un server di rete TCP asincrono in grado di ricevere immagini JPEG inviate in tempo reale a frequenza elevata dalla telecamera del robot NAO. Il modulo integra modelli avanzati di computer vision basati su reti neurali convoluzionali. Tramite l'algoritmo YOLO (eseguito in formato ONNX per ragioni di efficienza), il server rileva la presenza del cane; se trovato, ne isola l'immagine e la invia a due classificatori specializzati operanti sotto ONNX Runtime per catalogarne lo stato emotivo e posturale, aggiornando successivamente lo stato del sistema in modo concorrente.

### Analisi Discorsiva delle Classi e Funzioni

#### Logica di Inizializzazione e Caricamento dei Modelli
All'importazione del modulo, vengono definite le directory dei modelli (`yolo11n.onnx`, `modelEmotion.onnx`, `modelPose.onnx`) e caricati i parametri statici da `config.json`. Il server imposta dinamicamente il dispositivo di calcolo (`device`) dando priorità a Apple Silicon Metal (`mps`) o a NVIDIA CUDA (`cuda`), ripiegando su `cpu` se nessun hardware grafico accelerato è disponibile. Successivamente, carica l'istanza YOLO e istanzia due `ort.InferenceSession` per l'esecuzione parallela su ONNX Runtime dei classificatori di emozione e di posa. Questa pre-inizializzazione garantisce che i pesi dei modelli risiedano stabilmente in memoria RAM/VRAM prima dell'inizio delle connessioni di rete. Viene infine creata la pipeline `transform` basata su `torchvision.transforms` per normalizzare e ridimensionare le immagini a $224 \times 224$ pixel, formato atteso dalle reti di classificazione.

#### Funzione `classify_emotion(img)`
Questa funzione esegue la classificazione dello stato d'animo del cane.
*   **Input**: Prende in input un tensore PyTorch `img` che rappresenta la bounding box ritagliata del cane, già ridimensionata e normalizzata.
*   **Elaborazione**: Converte il tensore in un array NumPy compatibile con ONNX Runtime e lo inserisce nel dizionario degli input con chiave `"input"`. Esegue l'inferenza sincrona tramite `emotion_session.run()`. L'output grezzo (i logits) viene convertito in un tensore PyTorch su cui viene applicata la funzione matematica Softmax per ottenere una distribuzione probabilistica normalizzata tra le classi. La funzione `torch.max(probabilities, 1)` estrae la confidenza massima e l'indice della classe predetta.
*   **Output**: Restituisce una tupla contenente l'etichetta dell'emozione decodificata (es. `"Happy"`, `"Angry"`, `"Sad"`) e la percentuale di confidenza associata (valore da `0` a `100`).

#### Funzione `pose_classify(img)`
Questa funzione determina la posa corporea del cane.
*   **Input**: Il tensore pre-processato `img`.
*   **Elaborazione**: Segue lo stesso flusso di `classify_emotion` ma esegue l'inferenza sulla sessione ONNX del classificatore di posa (`pose_session`). Calcola la probabilità normalizzata tramite Softmax e ricava l'indice predetto.
*   **Output**: Restituisce una tupla contenente la posa (es. `"Sit"`, `"Stand"`, `"Lie"`) e il relativo valore di confidenza percentuale.

#### Funzione `process_frame(frame)`
Questa funzione rappresenta la pipeline principale di elaborazione dell'immagine.
*   **Input**: Riceve un frame video rappresentato come array NumPy tridimensionale (altezza, larghezza, canali) in formato colore RGB.
*   **Elaborazione**: YOLO richiede il formato di colore BGR, pertanto la funzione converte il frame tramite la libreria OpenCV (`cv2.cvtColor`). Esegue la predizione YOLO con visualizzazione verbosa disabilitata (`verbose=False`). La funzione analizza l'output scorrendo le scatole di rilevamento (bounding box). Estrae le coordinate d'angolo (`x1`, `y1`, `x2`, `y2`), la confidenza di rilevamento (`score`) e l'indice di classe (`class_id`). Se la classe corrisponde all'etichetta del target primario (il cane, mappato nell'indice COCO), la funzione esegue un ritaglio (crop) dell'array NumPy originale usando coordinate sicure, prevenendo errori di overflow fuori dai bordi dell'immagine. Se il ritaglio è valido, lo trasforma in un oggetto immagine PIL, applica la pipeline di trasformazione per ridimensionarlo ed esegue i metodi `classify_emotion` e `pose_classify`. Successivamente, confronta i punteggi con la soglia minima di visione specificata in configurazione. Se una delle due classificazioni è sotto soglia, il relativo campo viene invalidato a `None` per prevenire falsi positivi.
*   **Output**: Restituisce una stringa formattata in formato JSON contenente l'emozione, la posa e le coordinate spaziali del rilevamento. Se nessun cane viene individuato nel frame, restituisce un JSON contenente solo valori nulli.

#### Funzione `handle_video_client(reader, writer)`
Questa funzione asincrona gestisce l'intero ciclo di vita di una singola sessione di streaming TCP stabilita con il robot NAO.
*   **Input**: Oggetti `reader` e `writer` di tipo `asyncio.Stream` per la lettura e scrittura non bloccante sul socket.
*   **Elaborazione**: La funzione opera all'interno di un ciclo continuo. Per prima cosa, attende la ricezione di 4 byte grezzi dal buffer di rete tramite `reader.readexactly(4)`. Questi byte rappresentano la lunghezza del pacchetto immagine imminente, codificata in formato binario intero unsigned a 32 bit (formato `"I"` di struct). Decodificata la lunghezza (`frame_size`), attende la ricezione di esattamente `frame_size` byte, contenenti l'immagine compressa in formato JPEG. L'immagine viene aperta con PIL e convertita in un array NumPy.
    
    A questo punto, si presenta una problematica cruciale nell'ingegneria del software asincrono: l'elaborazione del frame tramite YOLO e ONNX è un'operazione sincrona CPU/GPU bound estremamente onerosa. Se eseguita direttamente nell'event loop di `asyncio`, bloccherebbe la ricezione dei pacchetti audio e la reattività di tutti gli altri server del sistema. Per evitare ciò, viene delegata a un thread pool separato sfruttando la funzione:
    ```python
    result_json = await asyncio.to_thread(process_frame, frame)
    ```
    Al ritorno del calcolo nel thread, se le coordinate indicano che il cane è presente, la funzione acquisisce in modo asincrono il lock di stato, chiama `update_video()` e sveglia il cervello tramite `robot_state.data_ready_event.set()`. 
    
    Infine, invia i risultati serializzati JSON al robot, convertendo la stringa in byte, calcolando la lunghezza del pacchetto e scrivendola come header a 4 byte prima di spedire il corpo del messaggio. Chiama `await writer.drain()` per garantire il flush fisico dei dati sul socket di rete. Gestisce con cura le disconnessioni del socket (`asyncio.IncompleteReadError`, `BrokenPipeError`) rilasciando i descrittori nel blocco `finally` in modo da prevenire memory leak di rete.
*   **Output**: Nessuno. Gestisce la connessione di rete ed effettua l'aggiornamento dello stato condiviso.

#### Funzione `video_tcp_server(host, port)`
Questa funzione asincrona inizializza e avvia l'ascolto del server TCP.
*   **Input**: Indirizzo IP di bind `host` e porta TCP `port`.
*   **Elaborazione**: Invoca `asyncio.start_server()` passando la funzione handler `handle_video_client`. Utilizza il costrutto `async with server:` per mantenere il server attivo indefinitamente (`await server.serve_forever()`). Qualora il task venga cancellato dal server principale, l'intercettazione dell'eccezione `CancelledError` garantisce che il socket TCP venga chiuso e la porta rilasciata correttamente.

### Interazioni
Il modulo `video_module.py` comunica strettamente con:
*   `config.json` per caricare le soglie di confidenza e le impostazioni di rete.
*   `shared_state.py` per salvare atomicamente i risultati dell'elaborazione visiva e notificare il cervello della presenza di nuovi dati da processare.
*   Il client video del robot NAO tramite protocollo socket TCP binario personalizzato.

---

## 4. audio_module.py (Sottosistema di Percezione Uditiva)

### Scopo del Modulo
Il modulo `audio_module.py` costituisce il **sottosistema di percezione uditiva** del Super Server. Esso implementa un server WebSocket asincrono ad alta concorrenza dedicato a ricevere flussi di dati audio contiunui (campioni audio a 16 kHz PCM a 16 bit) registrati dai microfoni di NAO. I campioni audio vengono immagazzinati in un buffer circolare ad alto rendimento, da cui vengono estratte finestre temporali sovrapposte. Utilizzando la classe ausiliaria `AudioEmbeddingsExtractor`, il modulo calcola gli embedding acustici tramite il modello Wav2Vec2 e li classifica con una rete MLP (Multi-Layer Perceptron) per identificare l'abbaio del cane ("dog"), inviando i feedback vocali e luminosi (LED) al robot.

### Analisi Discorsiva delle Classi e Funzioni

#### Classe `AudioBuffer` (Buffer Circolare)
Questa classe è una struttura dati custom concepita per immagazzinare campioni audio in tempo reale ad alta frequenza, offrendo una coda di tipo sliding-window.

##### Metodo `__init__(self, buffer_size, window_size)`
*   **Input**: Dimensione massima del buffer `buffer_size` (in campioni) e dimensione della finestra d'analisi `window_size` (in campioni).
*   **Elaborazione**: Inizializza un array unidimensionale NumPy pre-allocato di zeri (`np.float32`) di lunghezza pari a `buffer_size` per ottimizzare le prestazioni in scrittura. Azzera il contatore dei campioni totali inseriti (`self.total_samples_count`).

##### Metodo `append(self, data)`
*   **Input**: Un array NumPy `data` contenente i nuovi campioni audio decodificati.
*   **Elaborazione**: Gestisce l'inserimento dei dati in base alla capacità residua. Se il buffer non è ancora pieno, inserisce i campioni sequenzialmente a partire dall'ultimo indice scritto. Se l'inserimento causerebbe un overflow, esegue un'operazione di scorrimento (shift) a sinistra degli elementi storici di una quantità pari a `len(data)`, sovrascrivendo l'audio più vecchio, e inserisce i nuovi campioni in coda (comportamento circolare). Imposta il contatore dei campioni totali al limite massimo consentito.
*   **Output**: Nessuno.

##### Metodo `is_ready(self)`
*   **Input**: Nessuno.
*   **Output**: Restituisce un booleano (`True`/`False`) che indica se sono stati accumulati campioni sufficienti a coprire almeno una finestra di inferenza completa (`window_size`).

##### Metodo `get_last_window(self)`
*   **Input**: Nessuno.
*   **Elaborazione**: Estrae e restituisce l'ultima sezione di array NumPy di dimensione pari a `window_size` dal buffer. Se il buffer è ancora in fase di riempimento iniziale, estrae l'audio disponibile dall'indice `0` fino a `total_samples_count`.
*   **Output**: Array NumPy contenente i campioni audio della finestra temporale corrente.

#### Funzione `load_classifier()`
Questa funzione carica i componenti del modello classificatore.
*   **Input**: Nessuno.
*   **Elaborazione**: Legge l'ordine delle etichette da `labels.json` e inizializza una sessione di inferenza ONNX Runtime (`ort.InferenceSession`) per il classificatore MLP (`bark_mlp_onnx.onnx`), rilevando se è presente hardware grafico CUDA.
*   **Output**: Restituisce una tupla contenente la sessione ONNX, la lista delle etichette di testo e la stringa identificativa del device di calcolo.

#### Funzione `prepare_embedding(embedding)`
Questa funzione uniforma la dimensionalità geometrica del vettore di embedding acustico.
*   **Input**: Un array NumPy o un tensore PyTorch rappresentante l'embedding estratto.
*   **Elaborazione**: Convertito il dato in un tensore PyTorch float, ne esamina il numero di dimensioni (`ndim`). Se l'embedding presenta 1 dimensione, aggiunge una dimensione batch in testa (`unsqueeze(0)`). Se presenta 2 dimensioni (dovuto a frame multipli prodotti dal transformer di Wav2Vec2), esegue una media aritmetica lungo l'asse dei frame per comprimere l'informazione temporale in un singolo vettore ad altezza fissa (pooling temporale).
*   **Output**: Tensore PyTorch normalizzato a due dimensioni.

#### Funzione `classify(mlp_session, embedding, device, labels)`
Questa funzione calcola l'inferenza finale sull'embedding acustico.
*   **Input**: La sessione ONNX del classificatore MLP, il tensore dell'embedding, il device e la lista delle etichette delle classi.
*   **Elaborazione**: Esegue la predizione ONNX passando il vettore di input come array NumPy. I logits restituiti in output vengono elaborati tramite una funzione Softmax PyTorch per ricavare le probabilità delle classi. Viene calcolato l'indice associato al valore di probabilità massimo.
*   **Output**: Restituisce una tupla con l'etichetta predetta (es. `"dog"`, `"ambient"`) e la lista completa delle probabilità.

#### Funzione `esegui_inferenza_audio(ring_buffer, extractor, model, device, labels)`
Questa funzione incapsula la pipeline di inferenza sincrona ed è progettata per essere eseguita in parallelo in un thread pool dedicato.
*   **Input**: Buffer circolare, estrattore di feature Wav2Vec2, modello ONNX MLP, device e le etichette delle classi.
*   **Elaborazione**: Estrae l'ultima finestra audio dal buffer circolare, la converte in tensore PyTorch e la passa all'estrattore `AudioEmbeddingsExtractor` per ricavare l'embedding. L'embedding viene preparato con `prepare_embedding` ed elaborato dal classificatore MLP con la funzione `classify()`.
*   **Output**: Restituisce la coppia (etichetta predetta, confidenza).

#### Funzione `handle_audio_connection(ws, model, labels, device, extractor)`
Questa funzione asincrona gestisce l'intero ciclo di vita di una connessione WebSocket stabilita con il NAO.
*   **Input**: Il socket di comunicazione WebSocket `ws` e i componenti dei modelli AI precaricati.
*   **Elaborazione**: Crea un buffer circolare `AudioBuffer` locale per la sessione corrente. Tramite un ciclo asincrono (`async for msg in ws`), riceve pacchetti JSON contenenti blocchi di campioni audio grezzi catturati dal microfono. Converte i valori degli interi PCM a 16 bit in float normalizzati in intervallo $[-1.0, 1.0]$ dividendoli per la costante di quantizzazione $32768.0$, e li accoda al buffer circolare.
    
    Al fine di non inficiare la frequenza di campionamento e non bloccare il WebSocket, l'elaborazione acustica di Wav2Vec2 e dell'MLP (che comporta un costo computazionale notevole) viene delegata a un thread parallelo tramite:
    ```python
    label, conf = await asyncio.to_thread(esegui_inferenza_audio, ring_buffer, extractor, model, device, labels)
    ```
    Terminato il calcolo nel thread, la funzione accede a una sezione critica protetta da `robot_state.state_lock` per leggere i comandi calcolati dal cervello cognitivo. Se `robot_state.trigger_action` è impostato a `True` (il cervello ha rilevato la coincidenza dei sensori e ha calcolato l'interazione), il server audio invia immediatamente al NAO un pacchetto WebSocket di tipo `"command"` contenente la stringa d'azione vocale (`action_message`) e la direttiva di cambiare i LED in verde, resettando il flag di trigger a `False`. In caso contrario, invia un pacchetto di tipo `"prediction"` contenente l'ultimo risultato acustico e il colore corrente dei LED (blu se solo visto, giallo se solo udito recente).
    
    Infine, la funzione aggiorna lo stato condiviso `robot_state` invocando `update_audio(label, conf)` sotto il lock di stato, ed emette un segnale chiamando `robot_state.data_ready_event.set()` per notificare il cervello.
*   **Output**: Nessuno.

#### Funzione `audio_websocket_server(host, port)`
Questa funzione configura e avvia il server WebSocket.
*   **Input**: Indirizzo IP di bind `host` e porta WebSocket `port`.
*   **Elaborazione**: Carica in memoria il classificatore MLP ONNX e l'estrattore di embedding Wav2Vec2. Successivamente, avvia l'ascolto di rete tramite la libreria `websockets.serve`, passando la funzione di gestione `handle_audio_connection` all'interno di una funzione lambda che inietta i modelli precaricati. Mantiene il server attivo indefinitamente in ascolto. In caso di chiusura, cattura `CancelledError` per liberare la porta.

### Interazioni
Il modulo `audio_module.py` comunica direttamente con:
*   `config.json` per estrarre la frequenza acustica, la dimensione del buffer e della finestra di calcolo.
*   `AudioEmbeddingsExtractor` (nel file `audio_embeddings_extractor.py`) per generare i vettori di feature da Wav2Vec2.
*   `shared_state.py` per scrivere le predizioni audio, leggere le azioni di feedback e impostare l'evento di notifica per il cervello.
*   Il robot fisico NAO tramite la rete WebSocket per ricevere il flusso acustico PCM e spedire le risposte d'interazione vocali e di comando LED.

---

## 5. brain_module.py (Motore Decisionale e Sensor Fusion)

### Scopo del Modulo
Il modulo `brain_module.py` rappresenta il **motore decisionale cognitivo e di Sensor Fusion** del Super Server. Il suo ruolo nell'architettura è equiparabile a quello di un cervello centrale: analizza e mette in relazione temporale i dati visivi (provenienti da `video_module.py`) e acustici (provenienti da `audio_module.py`) memorizzati nello stato condiviso. Il modulo implementa una **soglia dinamica contestuale** che aumenta la sensibilità acustica in presenza visiva del soggetto, seleziona una risposta vocale appropriata basata sull'emozione o sulla posa rilevata sul cane, comanda l'attuazione fisica del robot NAO, registra l'accaduto in un file di log CSV persistente e gestisce il riavvio resiliente del sistema in caso di errori critici imprevisti.

### Analisi Discorsiva delle Classi e Funzioni

#### Funzione `init_csv_log()`
Questa funzione prepara il file di logging.
*   **Input**: Nessuno.
*   **Elaborazione**: Controlla l'esistenza del file `log_interazioni.csv` nella cartella superiore. Se il file non è presente, lo crea e scrive l'intestazione delle colonne per documentare i log in modo strutturato.
*   **Output**: Nessuno.

#### Funzione `write_log(emo, pose, conf_audio, action_msg)`
Questa funzione effettua la registrazione persistente delle interazioni del robot.
*   **Input**: Emozione visiva (`emo`), posa visiva (`pose`), confidenza della classificazione dell'abbaio (`conf_audio`) e messaggio di feedback inviato al robot (`action_msg`).
*   **Elaborazione**: Genera una stringa temporale ad alta precisione comprensiva di millisecondi. Apre il file CSV in modalità append e scrive una nuova riga con i dati. Trattandosi di un'operazione di I/O sincrona e bloccante su disco, viene sempre eseguita all'interno di un thread pool asincrono (`asyncio.to_thread`) per evitare ritardi nell'event loop principale del server.
*   **Output**: Nessuno.

#### Classe `@dataclass CognitiveConfig`
Struttura dati concepita per raccogliere i parametri di configurazione del motore:
*   `soglia_base`: La confidenza minima (default `0.85`) richiesta per rilevare il cane per via acustica quando esso non è visibile.
*   `soglia_vista`: La soglia ribassata e facilitata (default `0.50`) usata quando il cane è nel campo visivo.
*   `tempo_memoria`: La durata della finestra di memoria a breve termine (default `10.0` secondi) per correlare eventi passati con dati presenti.
*   `messaggio_base`: Stringa di testo vocale di fallback.
*   `target_audio_label`: Etichetta acustica da monitorare (default `"dog"`).

#### Classe `CognitiveEngine`
Questa classe implementa l'algoritmo di fusione sensoriale basato su regole cognitive temporali.

##### Metodo `__init__(self, config)`
Il costruttore memorizza l'oggetto di configurazione `config` e inizializza a `0.0` i timestamp interni di memoria `self.last_video_time` (ultimo avvistamento del cane) e `self.last_audio_time` (ultimo abbaio validato).

##### Metodo `evaluate_sensor_fusion(self)`
Questo metodo implementa il ciclo infinito del cervello cognitivo.
*   **Elaborazione**: Il metodo opera all'interno di un ciclo `while True`. Per prima cosa, attende la notifica dell'evento asincrono `robot_state.data_ready_event` tramite:
    ```python
    await asyncio.wait_for(robot_state.data_ready_event.wait(), timeout=1.0)
    ```
    L'uso di un timeout a `1.0` secondo è una scelta di design cruciale: garantisce che il loop si sblocchi periodicamente anche se non giungono nuovi dati dai sensori. Questo permette al motore di invalidare i dati sensoriali storici che superano la durata massima di memoria breve termine (`tempo_memoria`). Risvegliato il loop, l'evento viene azzerato con `clear()`.
    
    Il motore acquisisce in modo thread-safe il lock `robot_state.state_lock` e copia in variabili locali le predizioni correnti. Calcola l'età dei dati audio e video rispetto al tempo di sistema corrente (`time.time()`). Se l'età supera `tempo_memoria`, i dati vengono invalidati impostandola a `None`. Se il cane è visibile, aggiorna il timer dell'ultimo avvistamento (`self.last_video_time`).
    
    Successivamente, calcola lo stato dei LED del robot da salvare in `robot_state.led_color`:
    *   Se il cane è stato visto di recente (età visiva $\le$ memoria) e non è stato sentito di recente, imposta i LED su **blu** (modalità rilevamento solo visivo).
    *   Se l'abbaio è stato sentito di recente con confidenza sufficiente ma il cane non è in vista, imposta i LED su **giallo** (modalità rilevamento solo acustico).
    *   In assenza di eventi recenti, i LED tornano **bianchi**.
    
    Il cervello calcola quindi la **soglia dinamica**: se il cane è stato visto di recente (`seen_recently` è True), la soglia acustica richiesta per convalidare l'abbaio viene impostata al valore più basso `soglia_vista` (`0.50`), facilitando il rilevamento in presenza di rumore ambientale. Se non è visibile, viene applicata la soglia severa `soglia_base` (`0.85`).
    
    Se la predizione audio corrente corrisponde a `"dog"` ed ha una confidenza pari o superiore alla soglia calcolata, viene aggiornato il timestamp dell'ultimo abbaio convalidato (`self.last_audio_time`) e la predizione viene cancellata dallo stato globale sotto lock per prevenire doppie letture dello stesso campione.
    
    Infine, viene attuata la **Sensor Fusion**: se il cane è stato avvistato visivamente di recente e contemporaneamente è stato registrato un abbaio valido all'interno della medesima finestra di memoria, viene invocato il metodo di trigger `self._trigger_action()`.

##### Metodo `_trigger_action(self, video, audio, soglia_usata, contesto)`
Questo metodo formula la reazione del robot NAO in presenza simultanea visiva e uditiva del cane.
*   **Elaborazione**: La funzione analizza l'emozione visiva e la posa del cane copiati in locale, applicando una logica a cascata per selezionare il messaggio verbale più consono:
    *   Se l'emozione è `"Happy"`, il robot dice: `"Che bel cane felice che sei!"`.
    *   Se l'emozione è `"Angry"`, il robot dice: `"Calmati, non essere arrabbiato."`.
    *   Se l'emozione è `"Sad"`, il robot dice: `"Perché sei triste, piccolo cagnolino?"`.
    *   Se l'emozione non è discriminante ma la posa è sdraiato (`"Lie"`), il robot dice: `"Alzati pigrone, non dormire!"`.
    *   Se la posa è seduto (`"Sit"`), il robot dice: `"Bravo cane, seduto e obbediente."`.
    *   Altrimenti, pronuncia il messaggio base di rilevamento.
    
    La funzione modifica quindi lo stato condiviso `robot_state` in modo atomico sotto lock: scrive il messaggio in `action_message`, imposta il flag `trigger_action = True` (che verrà consumato da `audio_module.py` per spedire il comando WebSocket) e cambia il colore dei LED in **verde** (modalità interazione attiva).
    
    Avvia in background il task asincrono non bloccante `write_log()` per scrivere la riga CSV. Infine, azzera i timer interni di memoria (`last_audio_time` e `last_video_time`) e pulisce le predizioni visive dallo stato globale per preparare il sistema alle interazioni successive.

#### Funzione `decision_maker()`
Questa funzione rappresenta il punto di ingresso asincrono del modulo cerebrale.
*   **Elaborazione**: Inizializza il file CSV, carica i parametri decisionali e di soglia dal file `config.json` (usando valori di default se non presenti) e istanzia la classe `CognitiveEngine`. 
    
    Per garantire l'alta disponibilità in produzione, il modulo implementa una logica di **auto-restart resiliente con backoff esponenziale** racchiusa in un loop infinito:
    ```python
    while True:
        try:
            await engine.evaluate_sensor_fusion()
            break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # Stampa errore e avvia riavvio graduato
            await asyncio.sleep(restart_delay)
            restart_delay = min(restart_delay * 2, MAX_RESTART_DELAY)
            engine = CognitiveEngine(config)
    ```
    Se si verifica un errore non gestito all'interno del motore (ad esempio un errore di I/O o di calcolo), il server non si arresta: l'eccezione viene catturata, stampata a console con il relativo stack trace, e il task viene riavviato con uno stato pulito dopo un'attesa raddoppiata ad ogni fallimento consecutivo (fino a un massimo di 30 secondi), garantendo la continuità operativa del Super Server.

### Interazioni
Il modulo `brain_module.py` comunica con:
*   `shared_state.py` per leggere ed azzerare i dati dei sensori e scrivere i comandi di trigger per il robot.
*   `config.json` per caricare le regole decisionali, le memorie temporali e i messaggi verbali.
*   Il file system per scrivere in modo append le righe nel file di log `log_interazioni.csv`.

---

## 6. main_super_server.py (Coordinatore del Ciclo di Vita)

### Scopo del Modulo
Il file `main_super_server.py` rappresenta il **punto d'ingresso principale e coordinatore del ciclo di vita** del Super Server. Il suo ruolo nell'architettura generale è quello di "direttore d'orchestra": ha il compito di caricare le configurazioni di rete globali dal file JSON, di inizializzare le componenti sincrone e asincrone dello stato condiviso e di avviare in parallelo, all'interno dello stesso event loop asincrono di `asyncio`, i tre task principali del server (il server video TCP, il server audio WebSocket e il loop del cervello cognitivo). Gestisce inoltre lo spegnimento sicuro (shutdown controllato) del server liberando le porte fisiche in uso.

### Analisi Discorsiva delle Classi e Funzioni

#### Funzione Asincrona `main()`
La funzione `main()` è il punto di avvio logico del server all'interno dell'event loop asincrono.
*   **Elaborazione**: 
    1.  Esegue la chiamata asincrona `await robot_state.init_async()`. Questo passaggio è fondamentale: garantisce che il lock mutex (`state_lock`) e l'evento di notifica dei dati (`data_ready_event`) contenuti nell'istanza globale di stato siano creati all'interno dell'event loop attivo, prevenendo errori di legame tra thread e task asincroni differenti.
    2.  Tenta di individuare e leggere il file di configurazione centrale `config.json`. Qualora il file sia mancante o corrotto, cattura l'eccezione, stampa a console un messaggio di avviso (`[WARNING]`) e istanzia un dizionario vuoto per permettere ai moduli successivi di caricare i propri parametri di fallback di default.
    3.  Estrae i parametri di rete dall'oggetto di configurazione: l'indirizzo IP di ascolto (`host_ip`, default `"0.0.0.0"`), la porta per lo streaming TCP del video (`porta_video_tcp`, default `8080`) e la porta del WebSocket audio (`porta_audio_ws`, default `8765`).
    4.  Crea tre task asincroni concorrenti registrandoli nell'event loop attivo tramite la funzione `asyncio.create_task()`:
        *   `task_video`: Avvia la funzione server `video_tcp_server(host, porta_video)`.
        *   `task_audio`: Avvia la funzione server `audio_websocket_server(host, porta_audio)`.
        *   `task_brain`: Avvia la funzione di monitoraggio cognitivo `decision_maker()`.
    5.  Utilizza la funzione `asyncio.gather(task_video, task_audio, task_brain)` per avviare l'esecuzione parallela e concorrente di tutti e tre i task. La funzione si sospende in attesa non bloccante. Se uno qualsiasi dei task lancia un'eccezione o riceve una richiesta di cancellazione (`asyncio.CancelledError`), questa viene propagata, consentendo di intercettare lo spegnimento.

#### Blocco `__name__ == "__main__"`
Questo blocco controlla se lo script è eseguito direttamente da console.
*   **Elaborazione**: Invoca la funzione di bootstrap `asyncio.run(main())`, che si occupa di istanziare l'event loop di Python, eseguire la funzione asincrona principale e chiudere l'event loop al termine del programma. Il blocco è inserito all'interno di una struttura di gestione delle eccezioni per intercettare l'evento di pressione tasti `KeyboardInterrupt` (CTRL+C). Quando l'utente preme CTRL+C, il server cattura l'interruzione, stampa a console un messaggio di avvenuta chiusura pulita e termina il processo con codice di stato `0`. Questo garantisce che tutti i socket TCP e WebSocket vengano chiusi regolarmente a livello di sistema operativo, liberando le porte di rete ed evitando errori di tipo "Address already in use" al successivo riavvio del server.

### Interazioni
Il modulo `main_super_server.py` interagisce direttamente con tutti i componenti primari dell'applicazione:
*   Importa ed esegue `video_tcp_server` dal modulo `video_module.py`.
*   Importa ed esegue `audio_websocket_server` dal modulo `audio_module.py`.
*   Importa ed esegue `decision_maker` dal modulo `brain_module.py`.
*   Importa e inizializza l'istanza globale `robot_state` dal modulo `shared_state.py`.
*   Carica il file di configurazione `config.json` per distribuire le impostazioni di indirizzamento IP e le porte a tutti i server.

---

## Schema Architetturale dei Flussi Dati e delle Interazioni
Di seguito viene mostrato lo schema delle interazioni e dei flussi informativi tra i vari moduli del Super Server NAO:

```mermaid
graph TD
    subgraph Client NAO [Robot Fisico NAO]
        NAO_Cam[Camera del NAO]
        NAO_Mic[Microfono del NAO]
        NAO_Act[Sintesi Vocale & LED]
    end

    subgraph Super Server [Super Server NAO]
        Config[(config.json)]
        State(shared_state.py <br> robot_state)
        
        VideoSrv[video_module.py <br> TCP Server]
        AudioSrv[audio_module.py <br> WebSocket Server]
        Brain[brain_module.py <br> Decision Maker]
        
        YOLO[Modello YOLO <br> ONNX]
        Emotion[Classificatore Emozioni <br> ONNX]
        Pose[Classificatore Pose <br> ONNX]
        
        Wav2Vec2[Estrattore Feature <br> Wav2Vec2]
        MLP[Classificatore Bark MLP <br> ONNX]
        
        LogFile[(log_interazioni.csv)]
    end

    %% Lettura Configurazione
    Config -.-> VideoSrv
    Config -.-> AudioSrv
    Config -.-> Brain

    %% Flusso Video
    NAO_Cam == "Frame JPEG (Socket TCP)" ==> VideoSrv
    VideoSrv --> YOLO
    YOLO --> Crop[Ritaglio Cane]
    Crop --> Emotion
    Crop --> Pose
    Emotion & Pose -->|Predizioni Visive| VideoSrv
    VideoSrv -->|update_video| State
    VideoSrv -.->|data_ready_event.set| State

    %% Flusso Audio
    NAO_Mic == "Campioni PCM (WebSockets)" ==> AudioSrv
    AudioSrv --> AudioBuf[AudioBuffer Circolare]
    AudioBuf -->|Finestra 5s| Wav2Vec2
    Wav2Vec2 -->|Embedding| MLP
    MLP -->|Predizione Audio| AudioSrv
    AudioSrv -->|update_audio| State
    AudioSrv -.->|data_ready_event.set| State

    %% Motore Decisionale & Sensor Fusion
    State -.->|data_ready_event.wait| Brain
    Brain -->|Legge Predizioni sotto Lock| State
    Brain -->|Sensor Fusion & Soglia Dinamica| Brain
    Brain -->|Scrittura Log| LogFile
    Brain -->|Scrive Azione sotto Lock| State

    %% Feedback al Robot
    State -->|Legge trigger_action| AudioSrv
    AudioSrv == "Comandi Vocali & LED (WebSockets)" ==> NAO_Act
```

---

## Conclusioni
L'architettura del **Super Server NAO** dimostra l'efficacia dell'approccio a microservizi asincroni ed eventi concorrenti applicato alla robotica di servizio. Separando nettamente le fasi di acquisizione visiva (via TCP), acquisizione uditiva (via WebSocket) e ragionamento cognitivo (tramite il modulo Brain), il sistema è in grado di elaborare in parallelo flussi di dati ad alta frequenza senza incorrere in colli di bottiglia o problemi di reattività. L'uso sistematico di primitivi di sincronizzazione asincrona (`asyncio.Lock` ed `asyncio.Event`) e di pool di esecuzione thread dedicati (`asyncio.to_thread`) garantisce la stabilità operativa complessiva e la correttezza formale dei dati, fornendo al robot NAO capacità cognitive avanzate e in tempo reale.
