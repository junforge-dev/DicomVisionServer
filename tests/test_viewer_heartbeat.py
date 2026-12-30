"""The two queued first frames can hold up even an otherwise healthy heartbeat."""
import json

from fastapi.testclient import TestClient

from app.main import app


def test_slow_compare_heartbeat_budget_is_negotiated():
    with TestClient(app).websocket_connect(
        "/socket.io/?EIO=4&transport=websocket", headers={"upgrade": "websocket"}
    ) as connection:
        packet = connection.receive_text()
        assert packet.startswith("0{")
        settings = json.loads(packet[1:])
        assert settings["pingInterval"] == 25_000
        assert settings["pingTimeout"] == 60_000
