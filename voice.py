import asyncio
import os
import re
import tempfile
import uuid
from pathlib import Path

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

_STT_MODEL: WhisperModel | None = None


def _get_stt_model() -> WhisperModel:
    global _STT_MODEL
    if _STT_MODEL is None:
        _STT_MODEL = WhisperModel("small", device="cpu", compute_type="int8")
    return _STT_MODEL


def clean_for_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[*_`#>-]+", " ", text)
    text = re.sub(r"[^\w\sáéíóúüñÁÉÍÓÚÜÑ.,;:¿?¡!()-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def listen(seconds: float = 5.0, sample_rate: int = 16000, prompt_enter: bool = True) -> str:
    if prompt_enter:
        input("Presiona Enter y habla...")
    audio = sd.rec(
        int(seconds * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    pcm = np.squeeze(audio)

    model = _get_stt_model()
    segments, _ = model.transcribe(pcm, language="es", vad_filter=True)
    return " ".join(seg.text.strip() for seg in segments).strip()


async def _synth_edge(text: str, out_path: Path, voice: str = "es-CO-SalomeNeural") -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice=voice)
    await communicate.save(str(out_path))


def _speak_offline(text: str) -> None:
    import pyttsx3

    engine = pyttsx3.init()
    engine.setProperty("rate", 175)
    for v in engine.getProperty("voices"):
        name = (getattr(v, "name", "") or "").lower()
        vid = (getattr(v, "id", "") or "").lower()
        if "spanish" in name or "es-" in vid or "es_" in vid:
            engine.setProperty("voice", v.id)
            break
    engine.say(text)
    engine.runAndWait()


def speak(text: str, prefer_online: bool = True) -> None:
    cleaned = clean_for_speech(text)
    if not cleaned:
        return

    if prefer_online:
        tmp_file = Path(tempfile.gettempdir()) / f"nexus_{uuid.uuid4().hex}.mp3"
        try:
            asyncio.run(_synth_edge(cleaned, tmp_file))

            import pygame

            pygame.mixer.init()
            try:
                pygame.mixer.music.load(str(tmp_file))
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    pygame.time.Clock().tick(10)
            finally:
                pygame.mixer.music.unload()
                pygame.mixer.quit()
            return
        except Exception:
            pass
        finally:
            tmp_file.unlink(missing_ok=True)

    _speak_offline(cleaned)