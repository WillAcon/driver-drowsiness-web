from __future__ import annotations

from dataclasses import replace

from fastapi.testclient import TestClient

from drowsiness.config import SessionConfig, load_settings
from web.backend.app import create_app
from web.backend.protocol import CLIENT_LANDMARK_IDS


def make_settings():  # type: ignore[no-untyped-def]
    return replace(load_settings(env={}), session=SessionConfig(log_events=False))


def client_points(face) -> list[list[float]]:  # type: ignore[no-untyped-def]
    points = face()
    return [[float(value) for value in points[index]] for index in CLIENT_LANDMARK_IDS]


def test_health_endpoint() -> None:
    client = TestClient(create_app(make_settings()))

    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "model" in payload


def test_index_is_served() -> None:
    client = TestClient(create_app(make_settings()))

    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Driver Drowsiness Detector" in response.text


def test_websocket_returns_report(face) -> None:  # type: ignore[no-untyped-def]
    client = TestClient(create_app(make_settings()))

    with client.websocket_connect("/ws") as websocket:
        hello = websocket.receive_json()
        assert hello["type"] == "hello"
        assert hello["session_id"]

        websocket.send_json(
            {
                "type": "landmarks",
                "width": 1280,
                "height": 720,
                "points": client_points(face),
            }
        )
        report = websocket.receive_json()

    assert report["type"] == "report"
    assert report["face"] is True
    assert report["state"] == "NORMAL"
    assert report["ear"] is not None


def test_websocket_reports_protocol_errors(face) -> None:  # type: ignore[no-untyped-def]
    client = TestClient(create_app(make_settings()))

    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()
        websocket.send_text("not-json")
        error = websocket.receive_json()

    assert error["type"] == "error"


def test_websocket_ping() -> None:
    client = TestClient(create_app(make_settings()))

    with client.websocket_connect("/ws") as websocket:
        websocket.receive_json()
        websocket.send_json({"type": "ping"})
        pong = websocket.receive_json()

    assert pong["type"] == "pong"
