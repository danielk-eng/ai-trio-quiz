"""Клиент cloud.ru Foundation Models для аудио: STT и TTS.

STT — OpenAI-совместимый POST /v1/audio/transcriptions
(модели GigaChat/GigaASR, openai/whisper-large-v3).

TTS — GigaChat/SaluteSpeech доступен только через Realtime WebSocket
wss://foundation-models.api.cloud.ru/v1/realtime: отправляем
response.create с аудио-выходом (PCM 16-bit mono 24 кГц) и собираем
base64-чанки из response.output_audio.delta до *done/error.

- ключ берётся из env CLOUDRU_API_KEY и никогда не логируется;
- без ключа offline=True: вызовы падают с AudioError("не настроен");
- ретраи с backoff на сетевых ошибках, 429 и 5xx;
- при ошибке «voice not supported» один раз повторяем с голосом по
  умолчанию (Bab-Freespeech), как в референсной реализации HA-GigaChat.
"""

from __future__ import annotations

import asyncio
import base64
import json
import struct
from dataclasses import dataclass

import httpx

try:
    import websockets
except ImportError:  # pragma: no cover - зависимость в requirements
    websockets = None

DEFAULT_BASE_URL = "https://foundation-models.api.cloud.ru/v1"
DEFAULT_STT_MODEL = "GigaChat/GigaASR"
DEFAULT_TTS_MODEL = "GigaChat/SaluteSpeech"
DEFAULT_TTS_VOICE = "Bab-Freespeech"
TTS_SAMPLE_RATE = 24000

# 9 голосов SaluteSpeech (24 кГц), коды из документации cloud.ru.
TTS_VOICES: list[tuple[str, str]] = [
    ("Bab-Freespeech", "Баб — свободная речь (жен.)"),
    ("Bab-Energetic", "Баб — энергичная (жен.)"),
    ("Bab-Debate", "Баб — дебаты (жен.)"),
    ("Mer-Operator", "Мер — оператор (муж.)"),
    ("Kaz-Lifelike", "Каз — естественная (жен.)"),
    ("Tsb-Freespeech", "Циб — свободная речь (муж.)"),
    ("Tsb-Hesitating", "Циб — неуверенный (муж.)"),
    ("Gli-Freespeech", "Гли — свободная речь (жен.)"),
    ("Gli-Operator", "Гли — оператор (жен.)"),
]

_TTS_VOICE_IDS = {v for v, _ in TTS_VOICES}
_RETRYABLE_STATUS = {408, 409, 425, 429}

_AUDIO_DELTA_EVENTS = {
    "response.audio.delta",
    "response.output_audio.delta",
    "audio.delta",
}
_AUDIO_DONE_EVENTS = {
    "response.audio.done",
    "response.output_audio.done",
    "response.done",
}
_AUDIO_ERROR_EVENTS = {"error", "response.failed"}


class AudioError(Exception):
    """Ошибка обращения к cloud.ru audio после ретраев или фатальный статус."""


@dataclass
class AudioSettings:
    base_url: str = DEFAULT_BASE_URL
    api_key: str | None = None
    stt_model: str = DEFAULT_STT_MODEL
    tts_model: str = DEFAULT_TTS_MODEL
    timeout: float = 90.0
    max_retries: int = 2
    backoff_base: float = 1.0

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "AudioSettings":
        import os
        env = os.environ if env is None else env
        return cls(
            base_url=env.get("AUDIO_BASE_URL",
                             env.get("LLM_BASE_URL", DEFAULT_BASE_URL)),
            api_key=env.get("CLOUDRU_API_KEY") or None,
            stt_model=env.get("AUDIO_STT_MODEL", DEFAULT_STT_MODEL),
            tts_model=env.get("AUDIO_TTS_MODEL", DEFAULT_TTS_MODEL),
            timeout=float(env.get("AUDIO_TIMEOUT", "90")),
            max_retries=int(env.get("AUDIO_MAX_RETRIES", "2")),
        )


def _pcm_to_wav(pcm: bytes, sample_rate: int = TTS_SAMPLE_RATE) -> bytes:
    """Оборачивает PCM 16-bit mono в WAV-контейнер."""
    if pcm.startswith(b"RIFF"):
        return pcm
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ", 16,
        1, 1, sample_rate, sample_rate * 2, 2, 16,
        b"data", len(pcm),
    )
    return header + pcm


class CloudRUAudio:
    """Async-клиент STT/TTS cloud.ru. Без ключа — offline, вызовы падают."""

    def __init__(
        self,
        settings: AudioSettings | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings or AudioSettings.from_env()
        self._http = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self.settings.timeout)
        )

    @property
    def offline(self) -> bool:
        return not self.settings.api_key

    async def close(self) -> None:
        await self._http.aclose()

    # ------------------------------------------------------------------
    # STT: OpenAI-совместимый /v1/audio/transcriptions
    # ------------------------------------------------------------------

    async def transcribe(
        self,
        audio: bytes,
        filename: str = "audio.webm",
        content_type: str = "audio/webm",
    ) -> str:
        """Распознаёт аудио и возвращает текст. Бросает AudioError."""
        if self.offline:
            raise AudioError("CLOUDRU_API_KEY не задан — голос недоступен")
        if not audio:
            raise AudioError("пустая аудиозапись")
        url = (f"{self.settings.base_url.rstrip('/')}"
               "/audio/transcriptions")
        headers = {"Authorization": f"Bearer {self.settings.api_key}"}
        last_error: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            try:
                resp = await self._http.post(
                    url,
                    headers=headers,
                    files={"file": (filename, audio, content_type)},
                    data={"model": self.settings.stt_model},
                    timeout=self.settings.timeout,
                )
                if resp.status_code in _RETRYABLE_STATUS \
                        or resp.status_code >= 500:
                    last_error = AudioError(
                        f"STT вернул статус {resp.status_code}")
                elif resp.status_code != 200:
                    raise AudioError(
                        f"STT вернул статус {resp.status_code}: "
                        f"{resp.text[:300]}")
                else:
                    try:
                        text = str(resp.json().get("text") or "").strip()
                    except json.JSONDecodeError as e:
                        raise AudioError("STT вернул не-JSON ответ") from e
                    if not text:
                        raise AudioError("STT вернул пустой текст")
                    return text
            except AudioError:
                raise
            except (httpx.TransportError, asyncio.TimeoutError) as e:
                last_error = e
            if attempt < self.settings.max_retries:
                await asyncio.sleep(self.settings.backoff_base * (2 ** attempt))
        raise AudioError(f"STT недоступен после ретраев: {last_error}") \
            from last_error

    # ------------------------------------------------------------------
    # TTS: GigaChat/SaluteSpeech через Realtime WebSocket
    # ------------------------------------------------------------------

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> bytes:
        """Синтезирует WAV (PCM 16-bit mono 24 кГц). Бросает AudioError."""
        if self.offline:
            raise AudioError("CLOUDRU_API_KEY не задан — голос недоступен")
        text = (text or "").strip()
        if not text:
            raise AudioError("пустой текст для озвучки")
        if websockets is None:
            raise AudioError("пакет websockets не установлен")
        if voice not in _TTS_VOICE_IDS:
            voice = DEFAULT_TTS_VOICE
        speed = min(4.0, max(0.25, float(speed or 1.0)))

        candidates = [voice] if voice == DEFAULT_TTS_VOICE \
            else [voice, DEFAULT_TTS_VOICE]
        last_error: Exception | None = None
        for v in candidates:
            try:
                return await self._synthesize_ws(text, v, speed)
            except _UnsupportedVoice:
                continue  # повторяем с голосом по умолчанию
            except AudioError as e:
                last_error = e
                break
        raise AudioError(
            f"TTS недоступен: {last_error or 'все голоса отклонены'}") \
            from last_error

    async def _synthesize_ws(self, text: str, voice: str,
                             speed: float) -> bytes:
        base = self.settings.base_url.rstrip("/")
        ws_url = base.replace("https://", "wss://", 1) \
            .replace("http://", "ws://", 1) + "/realtime"
        payload = {
            "type": "response.create",
            "model": self.settings.tts_model,
            "response": {
                "output_modalities": ["audio"],
                "audio": {
                    "output": {
                        "format": {"type": "audio/pcm",
                                   "rate": TTS_SAMPLE_RATE},
                        "voice": voice,
                        "speed": speed,
                    }
                },
                "input": [{
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                }],
            },
        }
        chunks: list[bytes] = []
        last_error: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            chunks = []
            try:
                async with asyncio.timeout(self.settings.timeout):
                    async with websockets.connect(
                        ws_url,
                        additional_headers={
                            "Authorization":
                                f"Bearer {self.settings.api_key}",
                        },
                        open_timeout=min(30.0, self.settings.timeout),
                        close_timeout=5,
                    ) as ws:
                        await ws.send(json.dumps(payload))
                        async for raw in ws:
                            if isinstance(raw, (bytes, bytearray)):
                                chunks.append(bytes(raw))
                                continue
                            data = json.loads(raw)
                            ev = data.get("type", "")
                            if ev in _AUDIO_DELTA_EVENTS:
                                b64 = data.get("delta") or data.get("audio")
                                if b64:
                                    chunks.append(base64.b64decode(b64))
                            elif ev in _AUDIO_DONE_EVENTS:
                                break
                            elif ev in _AUDIO_ERROR_EVENTS:
                                err = data.get("error") or {}
                                param = err.get("param") or ""
                                if "voice" in str(param):
                                    raise _UnsupportedVoice(str(err))
                                detail = json.dumps(
                                    data, ensure_ascii=False)[:300]
                                raise AudioError(f"TTS ошибка: {detail}")
            except _UnsupportedVoice:
                raise
            except AudioError:
                raise
            except (OSError, asyncio.TimeoutError,
                    websockets.WebSocketException) as e:
                last_error = e
            else:
                break
            if attempt < self.settings.max_retries:
                await asyncio.sleep(self.settings.backoff_base * (2 ** attempt))
        if last_error is not None and not chunks:
            raise AudioError(f"TTS недоступен: {last_error}") from last_error
        audio = b"".join(chunks)
        if not audio:
            raise AudioError("TTS вернул пустое аудио")
        return _pcm_to_wav(audio)


class _UnsupportedVoice(Exception):
    """Внутренний сигнал: голос отклонён сервером, пробуем дефолтный."""
