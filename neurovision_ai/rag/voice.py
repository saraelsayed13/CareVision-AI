"""
NeuroVision AI — Bilingual Voice-to-Text Helper (Arabic + English).

Primary : Groq Whisper (`whisper-large-v3-turbo`) — ultra-fast, strong Egyptian Arabic & English.
Backup  : Google Gemini (`gemini-3.5-flash-lite`) native audio transcription.
"""
from __future__ import annotations

import os
import wave
from io import BytesIO
from pathlib import Path

import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


def _is_silent_wav(audio_bytes: bytes) -> bool:
    """Reject near-silent recordings so Whisper never hallucinates 'Thank you.' on empty audio."""
    try:
        with wave.open(BytesIO(audio_bytes), "rb") as wf:
            if wf.getsampwidth() == 2:
                samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
                if samples.size == 0 or float(np.abs(samples).mean()) < 40.0:
                    return True
    except Exception:
        pass
    return False


def transcribe_audio(audio_bytes: bytes, filename: str = "voice.wav") -> str:
    """Transcribe recorded audio bytes in Arabic or English. Returns clean text or ''."""
    if not audio_bytes or len(audio_bytes) < 400 or _is_silent_wav(audio_bytes):
        return ""

    # 1. Primary: Groq Whisper Large-v3-Turbo
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        try:
            from groq import Groq

            client = Groq(api_key=groq_key)
            buf = BytesIO(audio_bytes)
            buf.name = filename or "voice.wav"
            resp = client.audio.transcriptions.create(
                file=(buf.name, buf.read()),
                model="whisper-large-v3-turbo",
                prompt="Medical health consultation in Arabic (including Egyptian Arabic) or English.",
                temperature=0.0,
            )
            text = (getattr(resp, "text", None) or "").strip()
            if text:
                return text
        except Exception:
            pass

    # 2. Backup: Gemini Audio Transcription
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if gemini_key:
        try:
            from google import genai
            from google.genai import types

            model_id = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
            client = genai.Client(api_key=gemini_key)
            resp = client.models.generate_content(
                model=model_id,
                contents=[
                    "Transcribe this spoken audio accurately in its original language (Arabic or English). "
                    "Output ONLY the exact spoken text with no extra commentary.",
                    types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                ],
            )
            return (resp.text or "").strip()
        except Exception:
            pass

    return ""
