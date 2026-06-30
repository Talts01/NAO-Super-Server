# 🧪 Manuale Operativo: Collaudo dell'Architettura Sensor Fusion Asincrona

Il presente documento fornisce una guida operativa rigorosa per la validazione dell'architettura distribuita di Sensor Fusion. La procedura illustra l'avvio e la gestione dei vari nodi del sistema (Server, Client Live e Client Locale) all'interno dell'ambiente di deploy.

---

## 1. Setup dell'Ambiente e Inizializzazione del Server

Il Server funge da orchestratore asincrono e motore di Sensor Fusion. Deve essere istanziato prima di qualsiasi client.

1. Aprire l'emulatore di terminale (es. PowerShell).
2. Attivare l'ambiente virtuale Python dedicato.
3. Posizionarsi nella directory specifica del server ed eseguire il main loop:

```bash
cd C:\Server_NAO\
python main_super_server.py
```

*Nota: Il nodo di computazione centrale deve permanere in ascolto (listening) durante tutte le fasi successive.*

---

## 2. Validazione Dinamica via Rete (Test Live)

Questa modalità impiega flussi multimediali catturati in tempo reale (es. da Smartphone via DroidCam e Microfono) per testare l'integrità del sistema in condizioni operative reali.
Scaricare e collegare DroidCam, sia su PC che su telefono, accertarsi che il PC sia collegato alla stessa rete del telefono.
L'avvio sincronizzato dei client Live (audio e video) è delegato a un orchestratore di test dedicato.

1. Assicurarsi che il Server sia in esecuzione come indicato nella Sezione 1.
2. Aprire un nuovo terminale, posizionarsi nella directory root del progetto e lanciare lo script di sincronizzazione:

```bash
cd C:\Client_NAO\test_live\
python run_sync_test.py
```

Questo script si occuperà di istanziare automaticamente i seguenti moduli client in sub-processi:
*   `Client_NAO\test_live\live_video_client.py`
*   `Client_NAO\test_live\live_audio_client.py`

---

## 3. Validazione tramite Dataset Statici (Test Locale)

Per verificare l'algoritmo di Sensor Fusion in modo deterministico e ripetibile, si utilizzano i client locali per iniettare file multimediali pre-registrati (`.mp4`, `.wav`).

1. Aprire un nuovo terminale (o due terminali separati per avviare i client individualmente).
2. Posizionarsi nella directory di test locale:

```bash
cd C:\Client_NAO\test_locale\
```

3. **Inizializzazione Client Video Locale:**
   Assicurarsi che il percorso del file `.mp4` sia correttamente configurato all'interno del modulo.
  

4. **Inizializzazione Client Audio Locale:**
   Assicurarsi che il file sorgente `.wav` sia indicato all'interno del modulo

5. **avviare il client**
    Aprire un nuovo terminale, posizionarsi nella directory root del progetto e lanciare lo script di sincronizzazione:

```bash
python run_sync_test.py
```
Questo script si occuperà di istanziare automaticamente i seguenti moduli client in sub-processi:
*   `Client_NAO\test_live\test_video_client.py`
*   `Client_NAO\test_live\test_audio_client.py`
---


