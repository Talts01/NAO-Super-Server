import subprocess
import time
import sys
import os

CREATE_NEW_CONSOLE = 0x00000010

def run_split_terminals_test():
    """
    Orchestra l'avvio concorrente dei client di test audio e video locali,
    lanciandoli in console separate (valido per sistemi Windows).
    """
    print("==================================================")
    print("🤖 Orchestratore Test: Modalità Finestre Separate")
    print("==================================================")
    
    audio_process = None
    video_process = None

    try:
        print("\n[Orchestratore] 🎧 Avvio test_audio_client.py nel Terminale 1...")
        audio_process = subprocess.Popen(
            [sys.executable, "test_audio_client.py"],
            creationflags=CREATE_NEW_CONSOLE
        )

        attesa_secondi = 3
        print(f"[Orchestratore] ⏳ Attendo {attesa_secondi} secondi per il caricamento del modello Audio...")
        for i in range(attesa_secondi, 0, -1):
            print(f"    Mancano {i} secondi...")
            time.sleep(1)

        print("[Orchestratore] ✅ Sincronizzazione stimata completata!")

        print("\n[Orchestratore] 📹 Avvio test_video_client.py nel Terminale 2...")
        video_process = subprocess.Popen(
            [sys.executable, "test_video_client.py"],
            creationflags=CREATE_NEW_CONSOLE
        )

        print("\n[Orchestratore] 🚀 Pipeline avviata con successo in finestre separate!")
        print("Premi CTRL+C per terminare entrambi i processi.\n")

        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n[Orchestratore] 🛑 Ricevuto CTRL+C. Chiusura delle finestre esterne...")
    except Exception as e:
        print(f"\n[Orchestratore] ❌ Errore critico: {e}")
    finally:
        if audio_process:
            audio_process.terminate()
        if video_process:
            video_process.terminate()
        print("[Orchestratore] ✅ Tutte le finestre esterne sono state chiuse.")

if __name__ == "__main__":
    run_split_terminals_test()