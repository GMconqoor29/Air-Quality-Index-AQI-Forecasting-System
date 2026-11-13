import os
import tempfile
import unittest
from datetime import datetime

from src.serving.ingestor import VN_TZ, RealtimeDataStore
from src.serving.mqtt_bridge import parse_mqtt_uri


def airsense_payload(**overrides):
    payload = {
        "schemaVersion": 1,
        "deviceId": "AIRSENSE-001",
        "messageId": "AIRSENSE-001:b7f3a901:100000",
        "bootId": "b7f3a901",
        "sequence": 100000,
        "uptimeMs": 45200,
        "timeQuality": "UNSYNCED",
        "measuredAt": None,
        "reportIntervalSec": 30,
        "values": {
            "temperatureC": 26.4,
            "humidityPct": 58.2,
            "gasRelative": None,
            "dustEstimateUgM3": None,
        },
        "raw": {},
        "quality": {"dht22": "VALID", "scd40": "VALID"},
        "calibration": {"gasId": None, "dustId": None},
    }
    payload.update(overrides)
    return payload


class TestAirSenseIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = RealtimeDataStore(db_path=os.path.join(self.tmp.name, "t.db"))
        # CSV export writes to the real Dataset/ folder; disable it so tests never touch real data.
        self.store.export_collected_csv = lambda *args, **kwargs: {}
        self.store.export_sensor_csv = lambda *args, **kwargs: {}
        self.store.ensure_warm_start(hours=72)
        self.hour = datetime.now(VN_TZ).replace(minute=0, second=0, microsecond=0)

    def tearDown(self):
        self.tmp.cleanup()

    def test_payload_detection(self):
        self.assertTrue(self.store.is_airsense_payload(airsense_payload()))
        self.assertFalse(self.store.is_airsense_payload({"pm25": 10}))

    def test_sensor_stored_separately_and_fused_on_read(self):
        ref_before = self.store.get_current_reading()
        r1 = self.store.ingest_airsense_telemetry(airsense_payload())
        r2 = self.store.ingest_airsense_telemetry(
            airsense_payload(
                messageId="AIRSENSE-001:b7f3a901:100001",
                sequence=100001,
                values={
                    "temperatureC": 28.4,
                    "humidityPct": 62.2,
                    "gasRelative": None,
                    "dustEstimateUgM3": None,
                },
            )
        )
        self.assertEqual(r1["status"], "ingested")
        self.assertEqual(r2["status"], "ingested")

        # API reference table must stay untouched
        self.assertEqual(self.store.get_current_reading(), ref_before)

        # Sub-hourly readings are all preserved in sensor_telemetry
        raw_items = self.store.get_sensor_telemetry(device_id="AIRSENSE-001")
        self.assertEqual(len(raw_items), 2)
        self.assertEqual(raw_items[0]["temperature"], 26.4)
        self.assertEqual(raw_items[1]["temperature"], 28.4)

        # Read-time fusion averages (26.4, 28.4) -> 27.4 and (58.2, 62.2) -> 60.2
        fused = self.store.get_fused_readings(hours=1, device_id="AIRSENSE-001")[-1]
        self.assertEqual(fused["source"], "esp32_fused")
        self.assertEqual(fused["temperature"], 27.4)
        self.assertEqual(fused["relativeHumidity"], 60.2)
        self.assertEqual(fused["pm25"], ref_before["pm25"])
        self.assertEqual(fused["pressure"], ref_before["pressure"])

    def test_valid_dust_estimate_is_used_as_pm25_in_fused_view(self):
        payload = airsense_payload(
            values={
                "temperatureC": 25.0,
                "humidityPct": 60.0,
                "gasRelative": None,
                "dustEstimateUgM3": 40.0,
            },
            quality={"dht22": "VALID", "scd40": "VALID", "dust": "VALID"},
        )
        res = self.store.ingest_airsense_telemetry(payload)
        self.assertEqual(res["status"], "ingested")
        self.assertEqual(res["telemetry"]["dustEstimate"], 40.0)
        fused = self.store.get_fused_readings(hours=1, device_id="AIRSENSE-001")[-1]
        self.assertEqual(fused["source"], "esp32_sensor")
        self.assertEqual(fused["pm25"], 40.0)

    def test_invalid_sensor_updates_health_only(self):
        before = self.store.get_current_reading()
        payload = airsense_payload(
            values={
                "temperatureC": None,
                "humidityPct": None,
                "gasRelative": None,
                "dustEstimateUgM3": None,
            },
            quality={"dht22": "INVALID", "scd40": "UNAVAILABLE"},
        )
        result = self.store.ingest_airsense_telemetry(payload)
        self.assertEqual(result["status"], "health_only")
        self.assertEqual(self.store.get_current_reading(), before)
        self.assertEqual(self.store.get_sensor_telemetry(device_id="AIRSENSE-001"), [])
        device = self.store.get_devices()[0]
        self.assertEqual(device["quality"]["dht22"], "INVALID")
        self.assertIsNone(device["temperature"])

    def test_replay_is_ignored_and_device_is_online(self):
        self.store.ingest_airsense_telemetry(airsense_payload())
        replay = self.store.ingest_airsense_telemetry(airsense_payload())
        self.assertEqual(replay["status"], "replay")
        devices = self.store.get_devices()
        self.assertEqual(len(devices), 1)
        self.assertTrue(devices[0]["online"])
        self.assertEqual(devices[0]["sequence"], 100000)

    def test_rejects_bad_schema_version(self):
        with self.assertRaises(ValueError):
            self.store.ingest_airsense_telemetry(airsense_payload(schemaVersion=99))

    def test_v2_protocol_extensible_sensors_and_brownout_alerts(self):
        v2_payload = {
            "schemaVersion": 2,
            "deviceId": "AIRSENSE-001",
            "messageId": "AIRSENSE-001:b7f3a901:200001",
            "bootId": "b7f3a901",
            "sequence": 200001,
            "uptimeMs": 60000,
            "timeQuality": "UNSYNCED",
            "measuredAt": None,
            "reportIntervalSec": 30,
            "diagnostics": {"resetReason": "BROWNOUT", "brownoutCount": 3},
            "sensors": {
                "dht22": {
                    "status": "INVALID",
                    "error": "NO_RESPONSE",
                    "channels": {"temperatureC": None, "humidityPct": None},
                },
                "scd40": {
                    "status": "VALID",
                    "error": None,
                    "channels": {"co2Ppm": 815, "temperatureC": 27.5, "humidityPct": 61.0},
                },
                "pms7003": {
                    "status": "VALID",
                    "error": None,
                    "channels": {"pm25UgM3": 42.5, "pm10UgM3": 68.0},
                },
                "bme280": {
                    "status": "VALID",
                    "error": None,
                    "channels": {"pressureHpa": 1012.4},
                },
            },
        }
        self.assertTrue(self.store.is_airsense_payload(v2_payload))
        res = self.store.ingest_airsense_telemetry(v2_payload)
        self.assertEqual(res["status"], "ingested")
        self.assertEqual(res["telemetry"]["temperature"], 27.5)
        self.assertEqual(res["telemetry"]["relativeHumidity"], 61.0)
        self.assertEqual(res["telemetry"]["co2Ppm"], 815)
        self.assertEqual(res["telemetry"]["dustEstimate"], 42.5)
        self.assertEqual(res["telemetry"]["pm10"], 68.0)
        self.assertEqual(res["telemetry"]["pressure"], 1012.4)

        fused = self.store.get_fused_readings(hours=1, device_id="AIRSENSE-001")[-1]
        self.assertEqual(fused["source"], "esp32_sensor")
        self.assertEqual(fused["pm25"], 42.5)
        self.assertEqual(fused["pm10"], 68.0)
        self.assertEqual(fused["pressure"], 1012.4)

        device = self.store.get_devices()[0]
        self.assertEqual(device["co2Ppm"], 815)
        self.assertEqual(device["errors"]["dht22"], "NO_RESPONSE")
        self.assertEqual(device["diagnostics"]["brownoutCount"], 3)
        self.assertEqual(len(device["faultySensors"]), 1)
        self.assertEqual(device["faultySensors"][0]["sensor"], "dht22")
        self.assertEqual(device["faultySensors"][0]["status"], "INVALID")
        self.assertEqual(device["faultySensors"][0]["error"], "NO_RESPONSE")

        alerts = self.store.get_alerts(limit=10)
        alert_types = {a["type"] for a in alerts}
        self.assertIn("hardware_brownout", alert_types)
        self.assertIn("sensor_fault", alert_types)
        sensor_alert = next(a for a in alerts if a["type"] == "sensor_fault")
        self.assertIn("DHT22", sensor_alert["message"])
        self.assertIn("NO_RESPONSE", sensor_alert["message"])

        # Offline devices should emit `device_offline` rather than stale sensor faults
        with self.store._connect() as conn:
            conn.execute(
                "UPDATE devices SET last_seen = '2020-01-01T00:00:00+07:00' WHERE device_id = ?",
                ("AIRSENSE-001",),
            )
        offline_alerts = self.store.get_alerts(limit=10)
        offline_types = {a["type"] for a in offline_alerts}
        self.assertIn("device_offline", offline_types)
        self.assertNotIn("sensor_fault", offline_types)
        self.assertNotIn("hardware_brownout", offline_types)

    def test_parse_mqtt_uri(self):
        self.assertEqual(parse_mqtt_uri("tcp://broker:1883"), ("broker", 1883, False))
        self.assertEqual(parse_mqtt_uri("ssl://x.emqxsl.com:8883"), ("x.emqxsl.com", 8883, True))
        with self.assertRaises(ValueError):
            parse_mqtt_uri("http://broker")


if __name__ == "__main__":
    unittest.main()
