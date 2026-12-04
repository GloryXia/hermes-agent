"""Run a text round trip against the configured Qwen-Omni Realtime endpoint."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from speech.voice.live import (
    QwenRealtimeSession,
    build_qwen_session_update,
    classify_qwen_event,
    qwen_item_create,
    qwen_response_create,
    qwen_text_from_deltas,
    qwen_ws_url,
    resolve_qwen_credentials,
)


def roundtrip(session: QwenRealtimeSession) -> None:
    expected = iter((
        "session.created", "session.updated", "conversation.item.created",
        "response.text.delta", "response.text.done", "response.done",
    ))
    pending = next(expected)
    events = []
    final_text = ""
    session.send(build_qwen_session_update(
        modalities=["text"], voice="Tina", instructions="你是测试机器人，收到什么就简短复述什么",
    ))
    session.send(qwen_item_create("请回复：链路通了"))
    session.send(qwen_response_create())
    for event in session:
        print(event["type"], flush=True)
        events.append(event)
        if event["type"] == pending:
            pending = next(expected, None)
        kind = classify_qwen_event(event)
        if kind == "error":
            raise RuntimeError(json.dumps(event, ensure_ascii=False))
        if kind == "text_done":
            final_text = event["text"]
        if kind == "response_done":
            status = event["response"]["status"]
            if status != "completed":
                raise RuntimeError(f"Qwen response ended with status {status}")
            break
    if pending is not None:
        raise RuntimeError(f"Missing or out-of-order event: {pending}")
    if not final_text or qwen_text_from_deltas(events) != final_text:
        raise RuntimeError("Text deltas did not reconstruct a nonempty response.text.done")


def main() -> int:
    api_key = ""
    try:
        api_key, base_url, model, _voice = resolve_qwen_credentials()
        session = QwenRealtimeSession(qwen_ws_url(model, base_url), api_key, timeout=30)
        session.connect()
        try:
            roundtrip(session)
        finally:
            session.close()
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        print(message.replace(api_key, "[REDACTED]") if api_key else message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
