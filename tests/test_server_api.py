import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import src.serving.server as srv
from src.serving.ingestor import RealtimeDataStore


class _StubPredictor:
    def __init__(self):
        self._models_by_horizon = {1: {"XGBoost": object()}, 6: {"XGBoost": object()}}
        self.last_history_received = None

    def predict(self, records, horizon=1, model_name="Best available"):
        self.last_history_received = list(records)
        resolved = "XGBoost" if model_name in ("Best available", "", None) else model_name
        return {
            "predicted_aqi": 115,
            "predicted_aqi_raw": 115.2,
            "model_used": resolved,
            "confidence_interval": [100, 130],
            "horizon": horizon,
            "peak_probability": 0.12,
            "is_peak_warning": False,
        }

    def attach_rolling_predictions(self, records, horizon=1, model_name="Best available"):
        self.last_history_received = list(records)
        return [dict(r, predictedAqi=int(r.get("aqi", 100))) for r in records]


class _FakeContext:
    def __init__(self, db_path: str):
        self.store = RealtimeDataStore(db_path=db_path)
        self.store.export_collected_csv = lambda *args, **kwargs: {}
        self.store.export_sensor_csv = lambda *args, **kwargs: {}
        self.store.ensure_warm_start(hours=240)
        self.predictor = _StubPredictor()
        self.last_sync_result = {"status": "ok", "rows_updated": 0}
        self.mqtt_bridge = None
        self._lock = threading.Lock()

    def sync_now(self):
        return {"status": "ok", "rows_updated": 0}

    def ingest_airsense(self, payload: dict, transport: str):
        with self._lock:
            result = self.store.ingest_airsense_telemetry(payload, transport=transport)
            if result.get("telemetry"):
                history = self.store.get_fused_readings(hours=48, device_id=result["deviceId"])
                if len(history) >= 48:
                    fc = self.predictor.predict(history, horizon=1, model_name="Best available")
                    self.store.record_forecast(fc)
                    result["forecast_t1"] = fc
            return result


class TestServerHTTPAPI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.prev_ctx = srv.CTX
        srv.CTX = _FakeContext(os.path.join(self.tmp.name, "srv.db"))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), srv.AQIRequestHandler)
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        srv.CTX = self.prev_ctx
        self.tmp.cleanup()

    def _get(self, path: str):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}") as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: dict):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            try:
                return err.code, json.loads(err.read().decode("utf-8"))
            finally:
                err.close()

    def test_health_and_v2_telemetry_fused_end_to_end(self):
        status, health = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertIn("station_coords", health)

        v2_payload = {
            "schemaVersion": 2,
            "deviceId": "AIRSENSE-001",
            "messageId": "AIRSENSE-001:b7f3a901:300001",
            "bootId": "b7f3a901",
            "sequence": 300001,
            "uptimeMs": 60000,
            "timeQuality": "UNSYNCED",
            "measuredAt": None,
            "reportIntervalSec": 30,
            "diagnostics": {"resetReason": "BROWNOUT", "brownoutCount": 2},
            "sensors": {
                "dht22": {
                    "status": "INVALID",
                    "error": "NO_RESPONSE",
                    "channels": {"temperatureC": None, "humidityPct": None},
                },
                "scd40": {
                    "status": "VALID",
                    "error": None,
                    "channels": {"co2Ppm": 820, "temperatureC": 31.4, "humidityPct": 52.0},
                },
            },
        }
        code, ingest_res = self._post("/api/telemetry", v2_payload)
        self.assertEqual(code, 201)
        self.assertEqual(ingest_res["status"], "ingested")
        self.assertEqual(ingest_res["forecast_t1"]["predicted_aqi"], 115)

        # Replay returns 200
        code_rep, rep_res = self._post("/api/telemetry", v2_payload)
        self.assertEqual(code_rep, 200)
        self.assertEqual(rep_res["status"], "replay")

        # /api/devices exposes faultySensors, co2Ppm & brownout diagnostics
        _, devs = self._get("/api/devices")
        self.assertEqual(len(devs["devices"]), 1)
        d0 = devs["devices"][0]
        self.assertTrue(d0["online"])
        self.assertEqual(d0["co2Ppm"], 820)
        self.assertEqual(d0["faultySensors"][0]["sensor"], "dht22")
        self.assertEqual(d0["faultySensors"][0]["error"], "NO_RESPONSE")
        self.assertEqual(d0["diagnostics"]["brownoutCount"], 2)

        # /api/current?source=fused reflects ESP32 temperature & humidity
        _, cur = self._get("/api/current?source=fused")
        self.assertEqual(cur["source"], "esp32_fused")
        self.assertEqual(cur["temperature"], 31.4)
        self.assertEqual(cur["relativeHumidity"], 52.0)

        # /api/historical?hours=24&source=fused overlays latest ESP32 readings
        _, hist = self._get("/api/historical?hours=24&source=fused")
        self.assertEqual(len(hist), 24)
        self.assertEqual(hist[-1]["source"], "esp32_fused")
        self.assertEqual(hist[-1]["temperature"], 31.4)
        self.assertEqual(hist[-1]["predictedAqi"], hist[-1]["aqi"])

        # /api/forecast?source=fused feeds fused readings to predictor
        _, fc = self._get("/api/forecast?horizon=1&model=XGBoost&source=fused")
        self.assertEqual(fc["predicted_aqi"], 115)
        self.assertEqual(srv.CTX.predictor.last_history_received[-1]["temperature"], 31.4)

        # /api/sensor-telemetry returns raw CO2 ppm & sub-hourly sensor sample
        _, raw_tel = self._get("/api/sensor-telemetry?deviceId=AIRSENSE-001&limit=10")
        self.assertEqual(len(raw_tel["items"]), 1)
        self.assertEqual(raw_tel["items"][0]["co2Ppm"], 820)

        # /api/alerts emits hardware_brownout & sensor_fault
        _, alerts = self._get("/api/alerts")
        types = {a["type"] for a in alerts}
        self.assertIn("hardware_brownout", types)
        self.assertIn("sensor_fault", types)

    def test_bad_telemetry_and_unknown_route(self):
        code, body = self._post("/api/telemetry", {"schemaVersion": 99})
        self.assertEqual(code, 400)
        self.assertIn("error", body)

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/nonexistent")
        self.assertEqual(ctx.exception.code, 404)
        ctx.exception.close()


if __name__ == "__main__":
    unittest.main()
