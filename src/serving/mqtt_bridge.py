"""MQTT subscriber that feeds AirSense v1 telemetry into the forecasting backend.

Environment variables (same names as the AirSense project, so one broker config works):
    MQTT_ENABLED   "true" to start the bridge (default "false")
    MQTT_URI       tcp://host:1883 (plain) or ssl://host:8883 (TLS)
    MQTT_USERNAME  broker username (optional)
    MQTT_PASSWORD  broker password (optional)
    MQTT_TOPIC     subscription filter (default "airsense/+/telemetry")

Requires `paho-mqtt` (listed in requirements.txt). The import is lazy so the HTTP
server still runs without it when MQTT is disabled.
"""

import json
import os
import threading
import urllib.parse
from typing import Callable


def parse_mqtt_uri(uri: str) -> tuple[str, int, bool]:
    """Return (host, port, use_tls) from a tcp:// or ssl:// broker URI."""
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme not in ("tcp", "mqtt", "ssl", "mqtts"):
        raise ValueError(f"Unsupported MQTT_URI scheme '{parsed.scheme}' (use tcp:// or ssl://).")
    use_tls = parsed.scheme in ("ssl", "mqtts")
    if not parsed.hostname:
        raise ValueError("MQTT_URI has no host.")
    return parsed.hostname, parsed.port or (8883 if use_tls else 1883), use_tls


class AirSenseMqttBridge:
    def __init__(self, on_payload: Callable[[dict], None]):
        self._on_payload = on_payload
        self.uri = os.getenv("MQTT_URI", "tcp://127.0.0.1:1884")
        self.username = os.getenv("MQTT_USERNAME", "")
        self.password = os.getenv("MQTT_PASSWORD", "")
        self.topic = os.getenv("MQTT_TOPIC", "airsense/+/telemetry")
        self.connected = False
        self.messages_received = 0
        self.last_error: str | None = None
        self._client = None
        self._lock = threading.Lock()

    @staticmethod
    def enabled() -> bool:
        return os.getenv("MQTT_ENABLED", "false").strip().lower() in ("1", "true", "yes")

    def status(self) -> dict:
        return {
            "enabled": True,
            "broker": self.uri.split("@")[-1],
            "topic": self.topic,
            "connected": self.connected,
            "messagesReceived": self.messages_received,
            "lastError": self.last_error,
        }

    def start(self) -> None:
        try:
            import paho.mqtt.client as mqtt
        except ImportError as exc:
            self.last_error = "paho-mqtt is not installed (pip install paho-mqtt)"
            raise RuntimeError(self.last_error) from exc

        host, port, use_tls = parse_mqtt_uri(self.uri)
        if hasattr(mqtt, "CallbackAPIVersion"):  # paho-mqtt >= 2.0
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="aqi-forecast-backend")
        else:
            client = mqtt.Client(client_id="aqi-forecast-backend")
        if self.username:
            client.username_pw_set(self.username, self.password)
        if use_tls:
            client.tls_set()  # system CA bundle (EMQX Cloud uses a public CA)

        def on_connect(cl, userdata, flags, reason_code, *args):
            if hasattr(reason_code, "is_failure"):  # paho-mqtt 2.x ReasonCode
                failed = bool(reason_code.is_failure)
            else:  # paho-mqtt 1.x integer return code
                failed = reason_code != 0
            if failed:
                self.connected = False
                self.last_error = f"MQTT connect refused: {reason_code}"
                return
            self.connected = True
            self.last_error = None
            cl.subscribe(self.topic, qos=1)  # re-subscribe on every reconnect

        def on_disconnect(cl, userdata, *args):
            self.connected = False

        def on_message(cl, userdata, msg):
            try:
                payload = json.loads(msg.payload.decode("utf-8"))
                with self._lock:
                    self._on_payload(payload)
                self.messages_received += 1
            except Exception as exc:  # bad payloads must not kill the network loop
                self.last_error = f"{msg.topic}: {exc}"
                print(f"[MQTT Bridge] rejected message on {msg.topic}: {exc}")

        client.on_connect = on_connect
        client.on_disconnect = on_disconnect
        client.on_message = on_message
        client.reconnect_delay_set(min_delay=1, max_delay=60)
        client.connect_async(host, port, keepalive=60)
        client.loop_start()
        self._client = client

    def stop(self) -> None:
        if self._client is not None:
            self._client.loop_stop()
            self._client.disconnect()
            self._client = None
