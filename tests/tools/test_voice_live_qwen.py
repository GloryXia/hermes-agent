"""Offline wire contracts for the Qwen-Omni Realtime voice provider."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_cli import config
from speech.voice import live as live


@pytest.fixture
def capture():
    path = Path(__file__).resolve().parents[1] / "fixtures" / "qwen_realtime_capture.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_session_update_only_declares_modalities_voice_and_instructions():
    session = live.build_qwen_session_update()["session"]
    assert set(session) == {"modalities", "voice", "instructions"}
    assert session["modalities"] == ["text"]
    assert session["voice"] == "Tina"
    assert "Hermes" in session["instructions"]
    assert "Delegate" in session["instructions"]
    assert live.build_qwen_session_update("Tina", "Repeat briefly.", ["text"]) == {
        "type": "session.update",
        "session": {"modalities": ["text"], "voice": "Tina", "instructions": "Repeat briefly."},
    }


@pytest.mark.parametrize(("base_url", "expected"), [
    ("", "wss://cn-beijing.maas.qianwenaiapi.com/api-ws/v1/realtime?model=m%2F1"),
    ("wss://example.test/ws", "wss://example.test/ws?model=m%2F1"),
    ("wss://example.test/ws?version=1", "wss://example.test/ws?version=1&model=m%2F1"),
    ("wss://example.test/ws?model=selected&version=1", "wss://example.test/ws?model=selected&version=1"),
])
def test_ws_url_from_config(monkeypatch, base_url, expected):
    monkeypatch.setattr(config, "load_config", lambda: {"voice": {"realtime": {"qwen": {"base_url": base_url}}}})
    assert live.qwen_ws_url("m/1") == expected


def test_user_item_and_response_create():
    assert live.qwen_item_create("请回复：链路通了") == {
        "type": "conversation.item.create",
        "item": {"role": "user", "content": [{"type": "input_text", "text": "请回复：链路通了"}]},
    }
    assert live.qwen_response_create() == {"type": "response.create", "response": {}}


def test_classify_captured_events_and_reconstruct_text(capture):
    assert [live.classify_qwen_event(event) for event in capture] == [
        "session_ready", "session_ready", "item_created", "other", "other", "item_created",
        "other", "text_delta", "text_done", "other", "other", "response_done",
    ]
    done_text = next(event["text"] for event in capture if event["type"] == "response.text.done")
    assert live.qwen_text_from_deltas(capture) == done_text
    assert live.qwen_text_from_deltas(capture + capture) == done_text * 2
    assert live.classify_qwen_event({"type": "error"}) == "error"


def test_credentials_read_only_the_configured_env_name(monkeypatch):
    qwen = {"api_key_env": "TEST_QWEN_KEY", "base_url": "wss://example.test/ws",
            "model": "test-model", "voice": "test-voice"}
    monkeypatch.setattr(config, "load_config", lambda: {"voice": {"realtime": {"qwen": qwen}}})
    monkeypatch.setenv("DASHSCOPE_API_KEY", "default-test-value")
    monkeypatch.setenv("TEST_QWEN_KEY", "custom-test-value")
    assert live.resolve_qwen_credentials() == (
        "custom-test-value", "wss://example.test/ws", "test-model", "test-voice",
    )
    monkeypatch.delenv("TEST_QWEN_KEY")
    with pytest.raises(ValueError, match="TEST_QWEN_KEY"):
        live.resolve_qwen_credentials()


def test_credentials_defaults(monkeypatch):
    monkeypatch.setattr(config, "load_config", lambda: {})
    monkeypatch.setenv("DASHSCOPE_API_KEY", "default-test-value")
    assert live.resolve_qwen_credentials() == (
        "default-test-value", live.QWEN_WS_ENDPOINT, "qwen3.8-omni-flash-realtime", "Tina",
    )


@pytest.fixture
def connected(monkeypatch):
    connect = Mock()
    monkeypatch.setattr("websockets.sync.client.connect", connect)
    session = live.QwenRealtimeSession("wss://example.test/ws", "test-value")
    session.connect()
    connect.assert_called_once_with(
        "wss://example.test/ws", additional_headers={"Authorization": "Bearer test-value"},
        open_timeout=30,
    )
    return session, connect.return_value


def test_json_frames_and_terminal_events(connected, capture):
    session, socket = connected
    error = {"type": "error", "error": {"message": "test failure"}}
    socket.recv.side_effect = map(json.dumps, [*capture, error])
    event = live.qwen_item_create("你好")
    session.send(event)
    frame, = socket.send.call_args.args
    assert isinstance(frame, str)
    assert json.loads(frame) == event
    assert list(session) == capture
    assert list(session) == [error]
    session.close()
    socket.close.assert_called_once_with()


@pytest.mark.parametrize("key", ["tools", "functions"])
def test_transport_rejects_tool_declarations(connected, key):
    session, socket = connected
    event = live.build_qwen_session_update()
    event["session"][key] = []
    with pytest.raises(ValueError, match="tools or functions"):
        session.send(event)
    socket.send.assert_not_called()


def test_response_timeout_covers_the_whole_stream(monkeypatch, connected):
    session, socket = connected
    socket.recv.return_value = json.dumps({"type": "response.text.delta", "delta": "a"})
    monkeypatch.setattr(live, "time", Mock(monotonic=Mock(side_effect=[10, 12, 41])))
    events = iter(session)
    assert next(events)["delta"] == "a"
    with pytest.raises(TimeoutError):
        next(events)
    socket.recv.assert_called_once_with(timeout=28)
