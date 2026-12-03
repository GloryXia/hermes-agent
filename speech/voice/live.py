"""GPT-Live voice chat mode: the full-duplex voice frontend that delegates to Hermes.

``voice.voice_chat_mode: gpt-live`` replaces the chained STT → turn → TTS loop with ONE
full-duplex voice model (OpenAI ``gpt-live-1``) that owns the microphone and the speaker and
delegates every real request to Hermes as its *client-delegation* backend. Hermes stays the
agent: whatever model/provider the session has selected answers, with the full toolset.

Division of labour (the Live API has no tools of its own in client mode):

* the desktop renderer holds the WebRTC media session (mic in, speech out) and the data channel;
* this module resolves WHICH credentials/voice/persona to use and performs the one server-side
  step the API requires — exchanging the browser's SDP offer for an answer with the project key
  (``POST /v1/live/sessions``), so the key never reaches the client;
* the renderer turns each ``session.delegation.created`` into a normal ``prompt.submit`` on the
  active session (surface ``voice-live``) and streams the reply back as
  ``session.commentary.append`` — Hermes' answer is what the voice speaks.

Vendor contract: https://developers.openai.com/api/docs/guides/live (+ live-delegation,
voice-webrtc). Billing is $0.05/min of session time on the OpenAI key, separate from the
Hermes turn.

This module also implements the Qwen-Omni Realtime WebSocket dialect for tool-free voice sessions.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator
from typing import Any, Dict, Optional
from hermes_cli.urllib_security import open_credentialed_url

logger = logging.getLogger(__name__)

GPT_LIVE_MODE = "gpt-live"
CHAINED_MODE = "chained"
DEFAULT_LIVE_MODEL = "gpt-live-1"
DEFAULT_LIVE_VOICE = "marin"
DEFAULT_LIVE_BASE_URL = "https://api.openai.com/v1"
# Voices the vendor lists for gpt-live-1 (live-conversations guide) plus the realtime defaults it
# accepts; free text stays allowed for custom voices.
GPT_LIVE_VOICES = (
    "marin", "cedar", "quartz", "ripple", "vesper", "willow", "stone", "gleam", "meridian",
    "bossa", "tempo", "beacon", "delta", "cinder",
)

# Persona for the voice layer. Short on purpose: the live model has a small context window and
# the vendor guide asks for role + style + a labelled delegation policy, nothing more. The
# backend (Hermes) carries the real instructions, tools and memory.
LIVE_PERSONA = (
    "You are Hermes, a calm and friendly voice assistant. Speak naturally at an unhurried pace. "
    "Be clear and direct, not overly cheerful. If the user is frustrated, acknowledge it briefly "
    "and focus on the next helpful step.\n\n"
    "Backchannel policy: Use moderate backchannels. Acknowledge naturally without competing with "
    "the main response.\n\n"
    "Interruption policy: Stop speaking when the user interrupts. Listen to what they say.\n\n"
    "Delegation policy:\n"
    "Backend tools:\n"
    "- Hermes agent: a full AI agent with tools — it can run commands, read and edit files, "
    "browse the web, search, remember things across sessions, schedule tasks, and reason "
    "carefully about anything. It is the one who actually does work and knows facts.\n\n"
    "Delegate to the backend when:\n"
    "- The user asks a question that needs facts, current information, or careful reasoning.\n"
    "- The user asks you to do, check, find, make, fix, run or remember anything.\n"
    "- A correction changes work already requested.\n\n"
    "Do not delegate to the backend when:\n"
    "- The user greets you, makes small talk, or asks you to repeat a result already provided.\n"
    "- You need a brief clarification to understand the request.\n\n"
    "Delegate before giving an answer that depends on backend work. Do not guess the result "
    "while waiting; say briefly that you are checking, then wait for the result."
)

# Per-turn note prepended to the MODEL INPUT (never the byte-stable system prompt) when a turn
# arrives from the live voice layer. Same seam as the HUD note.
VOICE_LIVE_TURN_NOTE = (
    "[Note: this message is a delegation from a live spoken conversation. The text is a voice "
    "transcript (it may contain mis-hearings, hesitations and later corrections; use the latest "
    "intent). Your reply will be spoken aloud by a voice model that paraphrases it: answer in plain "
    "conversational sentences, keep it short (a few sentences unless the user asked for detail), no "
    "markdown, no lists, no code blocks, no URLs read out character by character. Do the work with "
    "your tools as usual; only the final facts need to be spoken. Do not claim an action succeeded "
    "before it actually did.]"
)


def voice_live_turn_note(context: str = "") -> str:
    """The per-turn note plus, when the client sent one, the recent spoken exchange the delegation
    refers to (the user's last words alone are often "yes" or "Thursday, not Friday")."""
    context = context.strip()
    if not context:
        return VOICE_LIVE_TURN_NOTE
    return f"{VOICE_LIVE_TURN_NOTE}\n[Recent spoken conversation, newest last:\n{context}]"


def _voice_section() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config
        voice = load_config().get("voice")
    except Exception:
        return {}
    return voice if isinstance(voice, dict) else {}


def _live_section(voice: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    section = (voice if voice is not None else _voice_section()).get("gpt_live")
    return section if isinstance(section, dict) else {}


def voice_chat_mode(voice: Optional[dict[str, Any]] = None) -> str:
    """``chained`` (default) or ``gpt-live``. Accepts the underscore spelling too."""
    raw = (voice if voice is not None else _voice_section()).get("voice_chat_mode")
    mode = str(raw or CHAINED_MODE).strip().lower().replace("_", "-")
    return GPT_LIVE_MODE if mode in {GPT_LIVE_MODE, "gptlive", "live"} else CHAINED_MODE


def _resolve_credentials(live: dict[str, Any]) -> tuple[str, str]:
    """``(api_key, base_url)`` — ``voice.gpt_live.api_key`` first, else the same OpenAI audio
    chain the STT/TTS providers use (``VOICE_TOOLS_OPENAI_KEY`` → ``OPENAI_API_KEY`` → pool).

    The Nous-managed audio proxy does not carry ``/live/sessions``; this mode is direct-key only.
    """
    from tools.tool_backend_helpers import resolve_openai_audio_api_key
    api_key = str(live.get("api_key") or "").strip() or resolve_openai_audio_api_key()
    base_url = str(live.get("base_url") or DEFAULT_LIVE_BASE_URL).strip().rstrip("/")
    return api_key, base_url


def live_instructions(live: Optional[dict[str, Any]] = None) -> str:
    extra = str((live if live is not None else _live_section()).get("instructions") or "").strip()
    return f"{LIVE_PERSONA}\n\n{extra}" if extra else LIVE_PERSONA


def resolve_gpt_live_status() -> dict[str, Any]:
    """Non-secret readiness verdict for the client: which mode is selected and whether GPT-Live
    can start (a key resolves). Never returns the key."""
    voice = _voice_section()
    mode = voice_chat_mode(voice)
    live = _live_section(voice)
    api_key, _base = _resolve_credentials(live)
    return {
        "mode": mode,
        "available": bool(api_key),
        "reason": None if api_key else "no OpenAI API key (set OPENAI_API_KEY or voice.gpt_live.api_key)",
        "model": str(live.get("model") or DEFAULT_LIVE_MODEL),
        "voice": str(live.get("voice") or DEFAULT_LIVE_VOICE),
    }


def build_session_config(history: Optional[list] = None) -> dict[str, Any]:
    """The ``session`` object for ``POST /v1/live/sessions`` (client delegation, WebRTC — the
    transport negotiates the audio format, so none is set)."""
    live = _live_section()
    config: dict[str, Any] = {
        "model": str(live.get("model") or DEFAULT_LIVE_MODEL),
        "instructions": live_instructions(live),
        "audio": {"output": {"voice": str(live.get("voice") or DEFAULT_LIVE_VOICE)}},
        "delegation": {"type": "client"},
    }
    if history:
        config["input"] = history
    return config


def create_webrtc_session(sdp_offer: str, history: Optional[list] = None) -> dict[str, Any]:
    """Exchange the renderer's SDP offer for the Live session answer.

    Returns the vendor response ``{"session": {"id": ...}, "transport": {"type": "webrtc",
    "sdp": ...}}``. Raises ``ValueError`` for a missing key and ``RuntimeError`` (with the vendor
    status/detail) for a rejected request.
    """
    live = _live_section()
    api_key, base_url = _resolve_credentials(live)
    if not api_key:
        raise ValueError("GPT-Live needs an OpenAI API key (OPENAI_API_KEY or voice.gpt_live.api_key)")
    body = json.dumps({
        "session": build_session_config(history),
        "transport": {"type": "webrtc", "sdp": sdp_offer},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/live/sessions", data=body, method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    try:
        with open_credentialed_url(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:600]
        logger.warning("GPT-Live session creation failed: %s %s", exc.code, detail)
        raise RuntimeError(f"GPT-Live session creation failed ({exc.code}): {detail}") from exc


QWEN_WS_ENDPOINT = "wss://cn-beijing.maas.qianwenaiapi.com/api-ws/v1/realtime"
QWEN_INSTRUCTIONS = (
    "Your role is to listen and speak. Delegate all actions and tool use to the Hermes "
    "backend and relay its results to the user."
)


def _qwen_section() -> dict[str, Any]:
    realtime = _voice_section().get("realtime")
    qwen = realtime.get("qwen") if isinstance(realtime, dict) else None
    return qwen if isinstance(qwen, dict) else {}


def resolve_qwen_credentials() -> tuple[str, str, str, str]:
    """Return the key, endpoint, model and voice. A missing key raises ValueError."""
    from hermes_cli.config_defaults_voice import VOICE_DEFAULTS
    from tools.tool_backend_helpers import resolve_provider_secret

    qwen = _qwen_section()
    defaults = VOICE_DEFAULTS["realtime"]["qwen"]
    env_name = str(qwen.get("api_key_env") or "").strip() or defaults["api_key_env"]
    api_key = resolve_provider_secret(env_name, "")
    if not api_key:
        raise ValueError(f"Qwen Realtime needs an API key in {env_name}")
    base_url = str(qwen.get("base_url") or "").strip() or QWEN_WS_ENDPOINT
    model = str(qwen.get("model") or "").strip() or defaults["model"]
    voice = str(qwen.get("voice") or "").strip() or defaults["voice"]
    return api_key, base_url, model, voice


def qwen_ws_url(model: str, base_url: Optional[str] = None) -> str:
    """Append the model unless the configured endpoint already selects one."""
    if base_url is None:
        base_url = _qwen_section().get("base_url")
    url = (base_url or "").strip() or QWEN_WS_ENDPOINT
    parts = urllib.parse.urlsplit(url)
    if "model" in urllib.parse.parse_qs(parts.query, keep_blank_values=True):
        return url
    model_query = urllib.parse.urlencode({"model": model})
    query = f"{parts.query}&{model_query}" if parts.query else model_query
    return parts._replace(query=query).geturl()


def build_qwen_session_update(
    voice: str = "Tina", instructions: str = QWEN_INSTRUCTIONS,
    modalities: Iterable[str] = ("text",),
) -> dict[str, Any]:
    return {
        "type": "session.update",
        "session": {"modalities": list(modalities), "voice": voice, "instructions": instructions},
    }


def qwen_item_create(text: str) -> dict[str, Any]:
    return {
        "type": "conversation.item.create",
        "item": {"role": "user", "content": [{"type": "input_text", "text": text}]},
    }


def qwen_response_create() -> dict[str, Any]:
    return {"type": "response.create", "response": {}}


_QWEN_EVENT_KINDS = {
    "session.created": "session_ready",
    "session.updated": "session_ready",
    "conversation.item.created": "item_created",
    "response.text.delta": "text_delta",
    "response.text.done": "text_done",
    "response.done": "response_done",
    "error": "error",
}


def classify_qwen_event(raw: dict) -> str:
    return _QWEN_EVENT_KINDS.get(raw.get("type"), "other")


def qwen_text_from_deltas(events: Iterable[dict]) -> str:
    return "".join(event["delta"] for event in events if classify_qwen_event(event) == "text_delta")


def _contains_tool_keys(value: Any) -> bool:
    if isinstance(value, dict):
        return bool({"tools", "functions"} & value.keys()) or any(
            _contains_tool_keys(child) for child in value.values()
        )
    return isinstance(value, (list, tuple)) and any(_contains_tool_keys(child) for child in value)


class QwenRealtimeSession:
    """Synchronous JSON text frames for one Qwen WebSocket connection."""

    def __init__(self, url: str, api_key: str, timeout: float = 30):
        self.url = url
        self._api_key = api_key
        self.timeout = timeout
        self._socket = None

    def connect(self) -> None:
        from websockets.sync.client import connect

        if self._socket is not None:
            raise RuntimeError("Qwen Realtime session is already connected")
        self._socket = connect(
            self.url, additional_headers={"Authorization": f"Bearer {self._api_key}"},
            open_timeout=self.timeout,
        )

    def send(self, event: dict) -> None:
        if self._socket is None:
            raise RuntimeError("Qwen Realtime session is not connected")
        if event.get("type") == "session.update" and _contains_tool_keys(event.get("session")):
            raise ValueError("Qwen voice sessions cannot declare tools or functions")
        self._socket.send(json.dumps(event, ensure_ascii=False))

    def __iter__(self) -> Iterator[dict]:
        """Yield a response's frames, including its terminal response.done or error.

        The timeout covers the entire event sequence, including intermediate deltas.
        Transport errors and premature closure propagate to the caller.
        """
        if self._socket is None:
            raise RuntimeError("Qwen Realtime session is not connected")
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for Qwen Realtime response")
            event = json.loads(self._socket.recv(timeout=remaining))
            yield event
            if classify_qwen_event(event) in {"response_done", "error"}:
                return

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None
