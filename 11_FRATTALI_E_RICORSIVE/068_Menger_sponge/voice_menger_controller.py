from __future__ import annotations

"""
voice_menger_controller.py

Controllo vocale base per generatore Menger.

Uso:
    python voice_menger_controller.py

Installazione:
    pip install SpeechRecognition pyaudio pyttsx3

Note:
- SpeechRecognition usa il microfono tramite PyAudio.
- In questa versione il riconoscimento usa il servizio Google di SpeechRecognition,
  quindi serve connessione internet.
- pyttsx3 è opzionale: se non funziona, il programma continua solo con testo a schermo.

Comandi vocali di esempio:
    livello zero
    livello uno
    livello due
    livello tre

    soglia uno
    soglia due
    soglia tre

    scala x uno punto cinque
    scala y due
    scala z zero punto cinque

    regola menger classico
    regola solo centro
    regola cornice

    esporta parametri
    stato
    aiuto
    esci
"""

import json
import re
from pathlib import Path
from typing import Any

try:
    import speech_recognition as sr
except ImportError:
    sr = None

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None


PARAMS_PATH = Path("voice_params.json")


DEFAULT_PARAMS: dict[str, Any] = {
    "level": 2,
    "division": 3,
    "remove_threshold": 2,
    "rule": "Menger classico / soglia",
    "scale_x": 1.0,
    "scale_y": 1.0,
    "scale_z": 1.0,
    "rotate_x": 0,
    "rotate_y": 0,
    "rotate_z": 0,
    "move_x": 0.0,
    "move_y": 0.0,
    "move_z": 0.0,
}


NUMBERS = {
    "zero": 0,
    "uno": 1,
    "una": 1,
    "due": 2,
    "tre": 3,
    "quattro": 4,
    "cinque": 5,
    "sei": 6,
    "sette": 7,
    "otto": 8,
    "nove": 9,
    "dieci": 10,
}


def speak(text: str) -> None:
    print(f"[assistente] {text}")

    if pyttsx3 is None:
        return

    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 165)
        engine.say(text)
        engine.runAndWait()
    except Exception:
        # Se il motore vocale fallisce, non blocchiamo il programma.
        pass


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = text.replace(",", ".")
    text = text.replace("virgola", "punto")
    text = text.replace("meno ", "-")
    text = re.sub(r"\s+", " ", text)
    return text


def parse_number(word_or_text: str) -> float | None:
    """
    Accetta:
    - "2"
    - "2.5"
    - "uno"
    - "uno punto cinque"
    - "zero punto cinque"
    """
    text = normalize_text(word_or_text)

    # numero scritto in cifre
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if match:
        return float(match.group(0))

    # numero semplice in lettere
    if text in NUMBERS:
        return float(NUMBERS[text])

    # "uno punto cinque"
    if " punto " in text:
        left, right = text.split(" punto ", 1)
        left = left.strip()
        right = right.strip()

        if left in NUMBERS:
            integer = NUMBERS[left]
        else:
            return None

        decimals = []
        for part in right.split():
            if part in NUMBERS:
                decimals.append(str(NUMBERS[part]))
            else:
                break

        if decimals:
            return float(f"{integer}.{''.join(decimals)}")

    return None


def save_params(params: dict[str, Any]) -> None:
    PARAMS_PATH.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")


def print_state(params: dict[str, Any]) -> None:
    print("\nPARAMETRI ATTUALI")
    print("-" * 40)
    for key, value in params.items():
        print(f"{key}: {value}")
    print("-" * 40)


def handle_command(text: str, params: dict[str, Any]) -> bool:
    """
    Ritorna False quando bisogna uscire.
    """
    text = normalize_text(text)
    print(f"[riconosciuto] {text}")

    if text in {"esci", "chiudi", "stop", "termina", "fine"}:
        speak("Chiudo il controllo vocale.")
        return False

    if "aiuto" in text:
        speak("Puoi dire livello due, soglia tre, scala z uno punto cinque, regola cornice, stato, oppure esporta parametri.")
        return True

    if "stato" in text:
        print_state(params)
        speak("Ho stampato lo stato dei parametri.")
        return True

    if "esporta" in text or "salva" in text:
        save_params(params)
        speak(f"Parametri salvati in {PARAMS_PATH.name}.")
        return True

    # livello
    if "livello" in text:
        value = parse_number(text.replace("livello", "").strip())
        if value is not None:
            params["level"] = int(max(0, min(4, round(value))))
            speak(f"Livello impostato a {params['level']}.")
        else:
            speak("Non ho capito il livello.")
        return True

    # divisione
    if "divisione" in text or "suddivisione" in text:
        value = parse_number(text.replace("divisione", "").replace("suddivisione", "").strip())
        if value is not None:
            value = int(round(value))
            if value in {3, 4, 5}:
                params["division"] = value
                speak(f"Divisione impostata a {value}.")
            else:
                speak("Per ora accetto solo divisione tre, quattro o cinque.")
        return True

    # soglia
    if "soglia" in text:
        value = parse_number(text.replace("soglia", "").strip())
        if value is not None:
            params["remove_threshold"] = int(max(1, min(3, round(value))))
            speak(f"Soglia impostata a {params['remove_threshold']}.")
        else:
            speak("Non ho capito la soglia.")
        return True

    # regole
    if "regola" in text:
        if "menger" in text or "classico" in text:
            params["rule"] = "Menger classico / soglia"
        elif "solo centro" in text or "centro interno" in text:
            params["rule"] = "Solo centro interno"
        elif "facce" in text:
            params["rule"] = "Solo centri delle facce"
        elif "assi" in text:
            params["rule"] = "Assi centrali"
        elif "cornice" in text:
            params["rule"] = "Cornice esterna"
        elif "diagonali" in text:
            params["rule"] = "Diagonali locali"
        else:
            speak("Non ho capito la regola.")
            return True

        speak(f"Regola impostata: {params['rule']}.")
        return True

    # scala
    for axis in ["x", "y", "z"]:
        if f"scala {axis}" in text:
            raw = text.split(f"scala {axis}", 1)[1].strip()
            value = parse_number(raw)
            if value is not None:
                params[f"scale_{axis}"] = float(max(0.1, min(10.0, value)))
                speak(f"Scala {axis.upper()} impostata a {params[f'scale_{axis}']}.")
            else:
                speak(f"Non ho capito la scala {axis.upper()}.")
            return True

    # rotazione
    for axis in ["x", "y", "z"]:
        if f"rotazione {axis}" in text or f"ruota {axis}" in text:
            raw = text.replace(f"rotazione {axis}", "").replace(f"ruota {axis}", "").strip()
            value = parse_number(raw)
            if value is not None:
                params[f"rotate_{axis}"] = int(max(-360, min(360, round(value))))
                speak(f"Rotazione {axis.upper()} impostata a {params[f'rotate_{axis}']} gradi.")
            else:
                speak(f"Non ho capito la rotazione {axis.upper()}.")
            return True

    # traslazione
    for axis in ["x", "y", "z"]:
        if f"traslazione {axis}" in text or f"sposta {axis}" in text:
            raw = text.replace(f"traslazione {axis}", "").replace(f"sposta {axis}", "").strip()
            value = parse_number(raw)
            if value is not None:
                params[f"move_{axis}"] = float(max(-10.0, min(10.0, value)))
                speak(f"Traslazione {axis.upper()} impostata a {params[f'move_{axis}']}.")
            else:
                speak(f"Non ho capito la traslazione {axis.upper()}.")
            return True

    speak("Comando non riconosciuto. Di' aiuto per vedere alcuni comandi.")
    return True


def load_params() -> dict[str, Any]:
    if PARAMS_PATH.exists():
        try:
            return json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    return DEFAULT_PARAMS.copy()


def main() -> None:
    if sr is None:
        print("Manca SpeechRecognition.")
        print("Installa con: pip install SpeechRecognition pyaudio pyttsx3")
        return

    params = load_params()

    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 300
    recognizer.dynamic_energy_threshold = True

    speak("Controllo vocale avviato. Di' aiuto per i comandi. Di' esci per chiudere.")

    try:
        with sr.Microphone() as source:
            print("Calibrazione rumore ambiente...")
            recognizer.adjust_for_ambient_noise(source, duration=1)

            running = True

            while running:
                print("\nParla adesso...")
                try:
                    audio = recognizer.listen(source, timeout=6, phrase_time_limit=5)
                except sr.WaitTimeoutError:
                    print("Nessun audio rilevato.")
                    continue

                try:
                    text = recognizer.recognize_google(audio, language="it-IT")
                except sr.UnknownValueError:
                    print("Non ho capito l'audio.")
                    continue
                except sr.RequestError as exc:
                    print(f"Errore servizio riconoscimento: {exc}")
                    print("Nota: questa versione richiede connessione internet.")
                    continue

                running = handle_command(text, params)

    except AttributeError:
        print("Microfono non disponibile: probabilmente manca PyAudio.")
        print("Prova: pip install pyaudio")
    except OSError as exc:
        print(f"Errore microfono: {exc}")
        print("Controlla che Windows consenta l'accesso al microfono a Python/terminale.")
    finally:
        save_params(params)
        print(f"Parametri finali salvati in {PARAMS_PATH}")


if __name__ == "__main__":
    main()
