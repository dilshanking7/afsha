"""Optional speech output and microphone transcription for Afsha."""

from __future__ import annotations

import asyncio
import ctypes
import importlib
import json
import os
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from core.user_config import (
    load_user_config,
    provider_api_key,
    save_user_config,
)

VOICE_PRESETS: dict[str, dict[str, str]] = {
    "jarvis-british-male": {
        "label": "JARVIS British Male",
        "edge_voice": "en-GB-RyanNeural",
        "offline_language": "en",
    },
    "indian-male-hindi": {
        "label": "Indian Male Hindi/Hinglish",
        "edge_voice": "hi-IN-MadhurNeural",
        "offline_language": "hi",
    },
    "indian-male-english": {
        "label": "Indian Male English",
        "edge_voice": "en-IN-PrabhatNeural",
        "offline_language": "en",
    },
    "indian-female-hindi": {
        "label": "Indian Female Hindi",
        "edge_voice": "hi-IN-SwaraNeural",
        "offline_language": "hi",
    },
    "indian-female-english": {
        "label": "Indian Female English",
        "edge_voice": "en-IN-NeerjaNeural",
        "offline_language": "en",
    },
}
DEFAULT_VOICE = "jarvis-british-male"
_MAX_SPEECH_CHARS = 4_000
_SAMPLE_TEXT = "Hello, this is Afsha. Your selected voice is ready."


def _is_windows() -> bool:
    return os.name == "nt"


class VoiceUnavailableError(RuntimeError):
    """Raised when an optional speech backend or audio device is unavailable."""


class VoiceEngine:
    """Select optional neural/offline voices and transcribe microphone input."""

    def __init__(self, provider: str | None = None) -> None:
        config = load_user_config()
        configured_voice = config.get("voice")
        self.voice_name = (
            configured_voice
            if configured_voice in VOICE_PRESETS
            else DEFAULT_VOICE
        )
        self.provider = provider

    @staticmethod
    def presets() -> list[dict[str, str]]:
        return [
            {"name": name, **details}
            for name, details in VOICE_PRESETS.items()
        ]

    def select(self, name: str, provider: str | None = None) -> str:
        normalized = name.strip().casefold()
        if normalized not in VOICE_PRESETS:
            choices = ", ".join(VOICE_PRESETS)
            raise ValueError(f"Unknown voice preset {name!r}. Choose from: {choices}")
        config = load_user_config()
        selected_provider = config["provider"] or provider or self.provider or "ollama"
        save_user_config(
            selected_provider,
            config["model"],
            voice=normalized,
        )
        self.voice_name = normalized
        return normalized

    async def speak(self, text: str, voice_name: str | None = None) -> str:
        """Speak text with Edge neural voices, then explicitly fall back offline."""
        message = text.strip()
        if not message:
            return "No speech to play."
        if len(message) > _MAX_SPEECH_CHARS:
            message = message[:_MAX_SPEECH_CHARS]
        selected = self._preset(voice_name or self.voice_name)
        edge_error: Exception | None = None
        try:
            await self._speak_edge(message, selected["edge_voice"])
            return "edge-tts"
        except Exception as error:
            edge_error = error
        try:
            await asyncio.to_thread(
                self._speak_offline,
                message,
                selected["offline_language"],
            )
            return "pyttsx3"
        except Exception as offline_error:
            raise VoiceUnavailableError(
                "Voice output unavailable. Edge TTS: "
                f"{type(edge_error).__name__}: {edge_error}; offline TTS: "
                f"{type(offline_error).__name__}: {offline_error}. "
                "Install Afsha with the [voice] extra and check audio output."
            ) from offline_error

    async def preview(self, voice_name: str | None = None) -> str:
        """Play a short sample using a selected voice preset."""
        return await self.speak(_SAMPLE_TEXT, voice_name)

    async def listen(self, gateway: Any, duration: int = 5) -> str:
        """Record a short microphone clip and transcribe via Groq or local Vosk."""
        if not 1 <= duration <= 15:
            raise ValueError("Recording duration must be between 1 and 15 seconds.")
        audio_path = await asyncio.to_thread(self._record_wav, duration)
        try:
            groq_key = os.getenv("GROQ_API_KEY") or provider_api_key("groq")
            if groq_key:
                temporary_client = not (
                    gateway.provider == "groq" and gateway.api_key == groq_key
                )
                client = (
                    AsyncOpenAI(
                        api_key=groq_key,
                        base_url="https://api.groq.com/openai/v1",
                    )
                    if temporary_client
                    else gateway.client
                )
                try:
                    with audio_path.open("rb") as audio_file:
                        result = await client.audio.transcriptions.create(
                            model="whisper-large-v3-turbo",
                            file=audio_file,
                            response_format="json",
                        )
                    transcript = getattr(result, "text", None)
                    if not isinstance(transcript, str) or not transcript.strip():
                        raise VoiceUnavailableError("Groq Whisper returned an empty transcript.")
                    return transcript.strip()
                except Exception as error:
                    local_model = os.getenv("AFSHA_VOSK_MODEL")
                    if not local_model:
                        raise VoiceUnavailableError(
                            "Groq Whisper transcription failed: "
                            f"{type(error).__name__}: {error}"
                        ) from error
                finally:
                    if temporary_client:
                        await client.close()
            local_model = os.getenv("AFSHA_VOSK_MODEL")
            if not local_model:
                raise VoiceUnavailableError(
                    "Voice input needs GROQ_API_KEY with the Groq provider or a local Vosk "
                    "model configured with AFSHA_VOSK_MODEL. Install the [voice] extra."
                )
            return await asyncio.to_thread(
                self._transcribe_vosk,
                audio_path,
                Path(local_model).expanduser(),
            )
        finally:
            audio_path.unlink(missing_ok=True)

    @staticmethod
    def _preset(name: str) -> dict[str, str]:
        try:
            return VOICE_PRESETS[name]
        except KeyError as error:
            raise ValueError(f"Unknown voice preset: {name}") from error

    @staticmethod
    async def _speak_edge(text: str, voice: str) -> None:
        try:
            edge_tts = importlib.import_module("edge_tts")
        except ImportError as error:
            raise VoiceUnavailableError(
                "Edge TTS is not installed. Install Afsha with the [voice] extra."
            ) from error
        temporary = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
        audio_path = Path(temporary.name)
        temporary.close()
        try:
            await edge_tts.Communicate(text, voice).save(str(audio_path))

            def play() -> None:
                try:
                    pygame = importlib.import_module("pygame")
                except ImportError as error:
                    if _is_windows():
                        VoiceEngine._play_windows_mp3(audio_path)
                        return
                    raise VoiceUnavailableError(
                        "MP3 playback requires pygame outside Windows."
                    ) from error
                initialized = False
                try:
                    pygame.mixer.init()
                    initialized = True
                    pygame.mixer.music.load(str(audio_path))
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.1)
                except Exception as pygame_error:
                    if not _is_windows():
                        raise
                    try:
                        VoiceEngine._play_windows_mp3(audio_path)
                    except Exception as windows_error:
                        raise VoiceUnavailableError(
                            "pygame playback failed "
                            f"({type(pygame_error).__name__}: {pygame_error}); "
                            "Windows MP3 playback failed "
                            f"({type(windows_error).__name__}: {windows_error})."
                        ) from windows_error
                finally:
                    if initialized:
                        pygame.mixer.quit()

            await asyncio.to_thread(play)
        finally:
            audio_path.unlink(missing_ok=True)

    @staticmethod
    def _play_windows_mp3(audio_path: Path) -> None:
        """Play an MP3 through Windows Media Control Interface without extra packages."""
        if not _is_windows():
            raise RuntimeError("Native MP3 playback is available only on Windows.")
        winmm = ctypes.WinDLL("winmm")
        send_command = winmm.mciSendStringW
        send_command.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_wchar_p,
            ctypes.c_uint,
            ctypes.c_void_p,
        ]
        send_command.restype = ctypes.c_uint

        def execute(command: str) -> None:
            error_code = send_command(command, None, 0, None)
            if error_code:
                raise VoiceUnavailableError(
                    f"Windows MP3 playback failed with MCI error {error_code}."
                )

        alias = "afsha_voice"
        execute(f'open "{audio_path.resolve()}" type mpegvideo alias {alias}')
        try:
            execute(f"play {alias} wait")
        finally:
            execute(f"close {alias}")

    @staticmethod
    def _speak_offline(text: str, language: str) -> None:
        try:
            pyttsx3 = importlib.import_module("pyttsx3")
        except ImportError as error:
            raise VoiceUnavailableError("Offline pyttsx3 is not installed.") from error
        engine = pyttsx3.init()
        voices = engine.getProperty("voices")
        for voice in voices:
            voice_id = str(getattr(voice, "id", "")).casefold()
            voice_name = str(getattr(voice, "name", "")).casefold()
            if language in voice_id or language in voice_name:
                engine.setProperty("voice", voice.id)
                break
        engine.say(text)
        engine.runAndWait()

    @staticmethod
    def _record_wav(duration: int) -> Path:
        try:
            sounddevice = importlib.import_module("sounddevice")
        except ImportError as error:
            raise VoiceUnavailableError(
                "Microphone input is optional. Install Afsha with the [voice] extra."
            ) from error
        sample_rate = 16_000
        try:
            audio = sounddevice.rec(
                int(duration * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
            )
            sounddevice.wait()
        except Exception as error:
            raise VoiceUnavailableError(
                f"Microphone recording failed: {type(error).__name__}: {error}. "
                "Check that an audio input device is connected and permitted."
            ) from error
        temporary = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        audio_path = Path(temporary.name)
        temporary.close()
        with wave.open(str(audio_path), "wb") as audio_file:
            audio_file.setnchannels(1)
            audio_file.setsampwidth(2)
            audio_file.setframerate(sample_rate)
            audio_file.writeframes(audio.tobytes())
        return audio_path

    @staticmethod
    def _transcribe_vosk(audio_path: Path, model_path: Path) -> str:
        if not model_path.is_dir():
            raise VoiceUnavailableError(
                f"Local Vosk model directory does not exist: {model_path}"
            )
        try:
            vosk = importlib.import_module("vosk")
        except ImportError as error:
            raise VoiceUnavailableError(
                "Local offline STT requires Vosk. Install Afsha with the [voice] extra."
            ) from error
        model = vosk.Model(str(model_path))
        recognizer = vosk.KaldiRecognizer(model, 16_000)
        with wave.open(str(audio_path), "rb") as audio_file:
            while True:
                chunk = audio_file.readframes(4_000)
                if not chunk:
                    break
                recognizer.AcceptWaveform(chunk)
        result = json.loads(recognizer.FinalResult())
        transcript = result.get("text")
        if not isinstance(transcript, str) or not transcript.strip():
            raise VoiceUnavailableError("Offline speech recognition returned no transcript.")
        return transcript.strip()
