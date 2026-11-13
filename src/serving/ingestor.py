"""Real-time SQLite store, OpenAQ v3 (Location 4946813 - ĐHBK) client, and ESP32 ingestor."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
import sqlite3
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd

from src.serving.aqi_calculator import compute_aqi_from_pm

VN_TZ = timezone(timedelta(hours=7))

# Maps firmware SensorDriver channel names (schema v2) to canonical backend columns.
# Adding a new sensor in firmware that reuses any of these channels requires no backend edits.
SENSOR_CHANNEL_REGISTRY = {
    "temperatureC": "temperature",
    "humidityPct": "relative_humidity",
    "co2Ppm": "co2_ppm",
    "pm25UgM3": "pm25",
    "dustEstimateUgM3": "pm25",
    "pm10UgM3": "pm10",
    "pressureHpa": "pressure",
}


def load_env_file(env_path: str = ".env") -> dict[str, str]:
    """Parse key=value pairs from `.env` into os.environ and return them."""
    loaded = {}
    if not os.path.exists(env_path):
        return loaded
    with open(env_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip("'").strip('"')
            os.environ.setdefault(k, v)
            loaded[k] = v
    return loaded


class RealtimeDataStore:
    """Manages SQLite persistence, OpenAQ v3 synchronization, and ESP32 telemetry."""

    def __init__(self, db_path: str | None = None):
        load_env_file()
        self.db_path = db_path or os.getenv("DB_PATH", "results/realtime_aqi.db")
        self.openaq_api_key = os.getenv("OPENAQ_API_KEY", "").strip()
        self.openaq_location_id = int(os.getenv("OPENAQ_LOCATION_ID", "4946813"))
        self.station_lat = float(os.getenv("STATION_LAT", "21.0056"))
        self.station_lon = float(os.getenv("STATION_LON", "105.8433"))
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=15000")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    timestamp TEXT PRIMARY KEY,
                    aqi INTEGER NOT NULL,
                    pm25 REAL NOT NULL,
                    pm10 REAL NOT NULL,
                    temperature REAL NOT NULL,
                    relative_humidity REAL NOT NULL,
                    pressure REAL NOT NULL,
                    source TEXT NOT NULL DEFAULT 'seed',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS forecasts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    issued_at TEXT NOT NULL,
                    target_timestamp TEXT NOT NULL,
                    horizon INTEGER NOT NULL,
                    model_used TEXT NOT NULL,
                    predicted_aqi INTEGER NOT NULL,
                    ci_low INTEGER NOT NULL,
                    ci_high INTEGER NOT NULL,
                    peak_prob REAL
                );

                CREATE TABLE IF NOT EXISTS devices (
                    device_id TEXT PRIMARY KEY,
                    last_seen TEXT NOT NULL,
                    last_message_id TEXT,
                    boot_id TEXT,
                    sequence INTEGER,
                    time_quality TEXT,
                    report_interval_sec INTEGER,
                    temperature REAL,
                    relative_humidity REAL,
                    co2_ppm INTEGER,
                    dust_estimate REAL,
                    quality_json TEXT,
                    errors_json TEXT,
                    sensors_json TEXT,
                    diagnostics_json TEXT,
                    transport TEXT
                );

                CREATE TABLE IF NOT EXISTS sensor_telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    device_id TEXT NOT NULL,
                    message_id TEXT,
                    recorded_at TEXT NOT NULL,
                    hour_timestamp TEXT NOT NULL,
                    sequence INTEGER,
                    temperature REAL,
                    relative_humidity REAL,
                    co2_ppm INTEGER,
                    dust_estimate REAL,
                    pm10 REAL,
                    pressure REAL,
                    quality_json TEXT,
                    errors_json TEXT,
                    sensors_json TEXT,
                    transport TEXT,
                    UNIQUE(device_id, message_id)
                );

                CREATE INDEX IF NOT EXISTS idx_sensor_telemetry_device_time
                    ON sensor_telemetry (device_id, recorded_at DESC);
                """
            )

            # Idempotent column migrations for existing databases created with schema v1.
            migrations = [
                ("devices", "co2_ppm", "INTEGER"),
                ("devices", "errors_json", "TEXT"),
                ("devices", "sensors_json", "TEXT"),
                ("devices", "diagnostics_json", "TEXT"),
                ("sensor_telemetry", "pm10", "REAL"),
                ("sensor_telemetry", "pressure", "REAL"),
                ("sensor_telemetry", "errors_json", "TEXT"),
                ("sensor_telemetry", "sensors_json", "TEXT"),
            ]
            for table, col, col_type in migrations:
                try:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")
                except sqlite3.OperationalError:
                    pass

    def ensure_warm_start(self, hours: int = 168) -> int:
        """Ensure at least `hours` contiguous hourly observations exist up to the current hour.

        Uses the tail of Hanoi historical observations (`Dataset/archive/2025.csv`)
        mapped onto the trailing `hours` window as a warm-start baseline, preserving
        any existing `openaq` or `esp32_sensor` rows.
        """
        now_hour = datetime.now(VN_TZ).replace(minute=0, second=0, microsecond=0)
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM observations").fetchone()
            existing_count = int(row["cnt"]) if row else 0

        # Check if the latest hour is already present and we have enough history
        latest = self.get_current_reading()
        if existing_count >= hours and latest is not None:
            latest_dt = pd.to_datetime(latest["timestamp"])
            if latest_dt.tzinfo is None:
                latest_dt = latest_dt.tz_localize(VN_TZ)
            if (now_hour - latest_dt).total_seconds() <= 3600:
                return existing_count

        csv_path = os.path.join("Dataset", "archive", "2025.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            df["Local Time"] = pd.to_datetime(df["Local Time"])
            df = df.sort_values("Local Time").drop_duplicates("Local Time").tail(hours + 24)
            df = df.ffill().bfill().tail(hours).reset_index(drop=True)
        else:
            df = None

        now_iso = datetime.now(VN_TZ).isoformat()
        inserted = 0
        with self._connect() as conn:
            for idx in range(hours):
                ts = now_hour - timedelta(hours=(hours - 1 - idx))
                ts_iso = ts.isoformat()

                # Do not overwrite live OpenAQ or ESP32 readings
                cur = conn.execute(
                    "SELECT source FROM observations WHERE timestamp = ?", (ts_iso,)
                ).fetchone()
                if cur and cur["source"] in ("openaq", "esp32_sensor"):
                    continue

                if df is not None and idx < len(df):
                    r = df.iloc[idx]
                    pm25 = float(r.get("PM25", 35.0))
                    pm10 = float(r.get("PM10", max(pm25 * 1.35, 45.0)))
                    temp = float(r.get("Temperature", 26.0))
                    rh = float(r.get("Relative Humidity", 75.0))
                    pres = float(r.get("Pressure", 1009.0))
                else:
                    pm25, pm10, temp, rh, pres = 35.0, 50.0, 26.0, 75.0, 1009.0

                aqi = compute_aqi_from_pm(pm25, pm10)
                if aqi is None:
                    aqi = 100

                conn.execute(
                    """
                    INSERT OR REPLACE INTO observations
                    (timestamp, aqi, pm25, pm10, temperature, relative_humidity, pressure, source, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts_iso,
                        int(aqi),
                        round(pm25, 1),
                        round(pm10, 1),
                        round(temp, 1),
                        round(rh, 1),
                        round(pres, 1),
                        "warm_start",
                        now_iso,
                    ),
                )
                inserted += 1
        return inserted

    def _http_get_json(self, url: str, headers: dict[str, str] | None = None, timeout: float = 10.0) -> dict:
        req = urllib.request.Request(url, headers=headers or {})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def sync_openaq_and_weather(self, hours: int = 72) -> dict:
        """Fetch hourly PM2.5/PM10 from OpenAQ v3 (Location 4946813 - ĐHBK) + meteo from Open-Meteo."""
        load_env_file()
        self.openaq_api_key = os.getenv("OPENAQ_API_KEY", self.openaq_api_key).strip()
        summary = {
            "openaq_location_id": self.openaq_location_id,
            "openaq_station": "Số 1 đường Giải Phóng - phường Bạch Mai - ĐHBK",
            "openaq_records_fetched": 0,
            "weather_records_fetched": 0,
            "rows_updated": 0,
            "status": "ok",
            "errors": [],
        }

        # 1. Fetch hourly weather (Temperature, Relative Humidity, Pressure) from Open-Meteo
        weather_by_hour: dict[str, dict] = {}
        try:
            past_days = min(92, max(7, int(hours // 24) + 2))
            meteo_url = (
                f"https://api.open-meteo.com/v1/forecast?"
                f"latitude={self.station_lat}&longitude={self.station_lon}"
                f"&hourly=temperature_2m,relative_humidity_2m,surface_pressure"
                f"&past_days={past_days}&forecast_days=1&timezone=Asia%2FBangkok"
            )
            meteo_data = self._http_get_json(meteo_url, timeout=8.0)
            hourly = meteo_data.get("hourly", {})
            times = hourly.get("time", [])
            temps = hourly.get("temperature_2m", [])
            rhs = hourly.get("relative_humidity_2m", [])
            press = hourly.get("surface_pressure", [])
            for t_str, temp, rh, pr in zip(times, temps, rhs, press):
                dt = pd.to_datetime(t_str).tz_localize(VN_TZ)
                weather_by_hour[dt.replace(minute=0, second=0, microsecond=0).isoformat()] = {
                    "temperature": float(temp) if temp is not None else None,
                    "relative_humidity": float(rh) if rh is not None else None,
                    "pressure": float(pr) if pr is not None else None,
                }
            summary["weather_records_fetched"] = len(weather_by_hour)
        except Exception as exc:
            summary["errors"].append(f"Open-Meteo: {exc}")

        # 2. Fetch PM2.5 & PM10 from OpenAQ v3 for Location 4946813 (Số 1 Giải Phóng - ĐHBK)
        pm_by_hour: dict[str, dict[str, float]] = {}
        if not self.openaq_api_key or self.openaq_api_key == "PASTE_YOUR_OPENAQ_API_KEY_HERE":
            summary["errors"].append("OPENAQ_API_KEY not configured in .env")
        else:
            headers = {
                "X-API-Key": self.openaq_api_key,
                "Accept": "application/json",
                "User-Agent": "Hanoi-AQI-Forecasting-System/1.0",
            }
            try:
                loc_url = f"https://api.openaq.org/v3/locations/{self.openaq_location_id}"
                loc_payload = self._http_get_json(loc_url, headers=headers, timeout=10.0)
                results = loc_payload.get("results", [])
                sensors = results[0].get("sensors", []) if results else []
                sensor_map = {}
                for s in sensors:
                    param_name = (s.get("parameter", {}) or {}).get("name", "").lower()
                    if param_name in ("pm25", "pm2.5", "pm10"):
                        norm_name = "pm25" if "25" in param_name or "2.5" in param_name else "pm10"
                        sensor_map[norm_name] = s.get("id")

                date_from = (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
                page_limit = min(1000, max(100, int(hours) + 24))
                past_days = min(92, max(7, int(hours // 24) + 2))
                for param_key, sensor_id in sensor_map.items():
                    if not sensor_id:
                        continue
                    hrs_url = (
                        f"https://api.openaq.org/v3/sensors/{sensor_id}/hours?"
                        f"datetime_from={urllib.parse.quote(date_from)}&limit={page_limit}"
                    )
                    hrs_payload = self._http_get_json(hrs_url, headers=headers, timeout=10.0)
                    for item in hrs_payload.get("results", []):
                        val = item.get("value")
                        period = item.get("period", {}) or {}
                        dt_obj = period.get("datetimeTo") or period.get("datetimeFrom") or {}
                        utc_str = dt_obj.get("utc") or dt_obj.get("local")
                        if val is None or not utc_str:
                            continue
                        dt = pd.to_datetime(utc_str)
                        if dt.tzinfo is None:
                            dt = dt.tz_localize(timezone.utc)
                        dt_vn = dt.astimezone(VN_TZ).replace(minute=0, second=0, microsecond=0)
                        iso_key = dt_vn.isoformat()
                        pm_by_hour.setdefault(iso_key, {})[param_key] = float(val)

                # 2b. Also fetch /latest from OpenAQ v3 to capture the newest reading if the current hour is still open
                try:
                    latest_url = f"https://api.openaq.org/v3/locations/{self.openaq_location_id}/latest"
                    latest_payload = self._http_get_json(latest_url, headers=headers, timeout=10.0)
                    sensor_id_to_param = {v: k for k, v in sensor_map.items() if v}
                    for item in latest_payload.get("results", []):
                        sid = item.get("sensorsId")
                        val = item.get("value")
                        dt_str = (item.get("datetime") or {}).get("utc") or (item.get("datetime") or {}).get("local")
                        param_key = sensor_id_to_param.get(sid)
                        if param_key and val is not None and dt_str:
                            dt = pd.to_datetime(dt_str)
                            if dt.tzinfo is None:
                                dt = dt.tz_localize(timezone.utc)
                            dt_vn = dt.astimezone(VN_TZ).replace(minute=0, second=0, microsecond=0)
                            iso_key = dt_vn.isoformat()
                            pm_by_hour.setdefault(iso_key, {}).setdefault(param_key, float(val))
                except Exception:
                    pass

                summary["openaq_records_fetched"] = len(pm_by_hour)
            except Exception as exc:
                summary["errors"].append(f"OpenAQ v3: {exc}")

        # 3. Forward-fill 1-hour gaps in OpenAQ PM2.5/PM10 (including the current hour if OpenAQ lags by 1h)
        now_hour_iso = datetime.now(VN_TZ).replace(minute=0, second=0, microsecond=0).isoformat()
        all_hours = sorted(
            h for h in (set(pm_by_hour.keys()) | set(weather_by_hour.keys()))
            if h <= now_hour_iso
        )
        last_valid_pm: dict[str, float] = {}
        last_valid_ts: pd.Timestamp | None = None
        for ts_iso in all_hours:
            cur_dt = pd.to_datetime(ts_iso)
            if ts_iso in pm_by_hour and "pm25" in pm_by_hour[ts_iso]:
                last_valid_pm = dict(pm_by_hour[ts_iso])
                last_valid_ts = cur_dt
            elif last_valid_ts is not None and (cur_dt - last_valid_ts).total_seconds() <= 7200:
                # Forward-fill up to 2 hours from the latest real OpenAQ reading so current hour isn't stale CSV
                pm_by_hour[ts_iso] = dict(last_valid_pm)

        now_iso = datetime.now(VN_TZ).isoformat()
        updated = 0
        with self._connect() as conn:
            for ts_iso in all_hours:
                pm_info = pm_by_hour.get(ts_iso, {})
                w_info = weather_by_hour.get(ts_iso, {})
                if not pm_info and not w_info:
                    continue

                existing = conn.execute(
                    "SELECT * FROM observations WHERE timestamp = ?", (ts_iso,)
                ).fetchone()
                # Preserve direct ESP32 sensor readings unless missing
                if existing and existing["source"] == "esp32_sensor":
                    continue

                pm25 = pm_info.get("pm25", existing["pm25"] if existing else None)
                if pm25 is None:
                    continue
                pm10 = pm_info.get("pm10", existing["pm10"] if existing else round(pm25 * 1.38, 1))
                temp = (
                    w_info["temperature"]
                    if w_info.get("temperature") is not None
                    else (existing["temperature"] if existing else 26.0)
                )
                rh = (
                    w_info["relative_humidity"]
                    if w_info.get("relative_humidity") is not None
                    else (existing["relative_humidity"] if existing else 75.0)
                )
                pres = (
                    w_info["pressure"]
                    if w_info.get("pressure") is not None
                    else (existing["pressure"] if existing else 1010.0)
                )

                aqi = compute_aqi_from_pm(pm25, pm10)
                if aqi is None:
                    continue

                source_tag = (
                    "openaq" if "pm25" in pm_info else (existing["source"] if existing else "warm_start")
                )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO observations
                    (timestamp, aqi, pm25, pm10, temperature, relative_humidity, pressure, source, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts_iso,
                        int(aqi),
                        round(float(pm25), 1),
                        round(float(pm10), 1),
                        round(float(temp), 1),
                        round(float(rh), 1),
                        round(float(pres), 1),
                        source_tag,
                        now_iso,
                    ),
                )
                updated += 1

        summary["rows_updated"] = updated
        if summary["errors"] and updated == 0:
            summary["status"] = "degraded"
        self.export_collected_csv()
        return summary

    def export_collected_csv(
        self,
        master_csv_path: str = "Dataset/openaq_dhbk_collected.csv",
        daily_dir: str = "Dataset/openaq_daily",
    ) -> dict:
        """Persist collected OpenAQ & ESP32 observations to CSV files (per FAIR2023 / Thesis Slide 24).

        Applies the 3 EDA cleaning steps on Slide 24:
          1. Reform and equidistant timestamps (hourly grid alignment)
          2. Remove outlier data (AQI > 400 or negative concentrations)
          3. Handle missing data (causal forward-fill up to 1 hour)
        Saves both:
          - Master dataset CSV (`Dataset/openaq_dhbk_collected.csv`) matching training schema
          - Daily CSV snapshot (`Dataset/openaq_daily/YYYY-MM-DD.csv`) like ThingsBoardController.py
        """
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT timestamp, aqi, pm25, pm10, temperature, relative_humidity, pressure, source
                FROM observations
                WHERE source IN ('openaq', 'esp32_sensor')
                ORDER BY timestamp ASC
                """
            ).fetchall()

        if not rows:
            return {"saved_rows": 0, "master_csv": master_csv_path}

        records = []
        for r in rows:
            dt = pd.to_datetime(r["timestamp"])
            if dt.tzinfo is not None:
                dt_local = dt.tz_convert(VN_TZ).tz_localize(None)
            else:
                dt_local = dt
            records.append(
                {
                    "Local Time": dt_local.strftime("%Y-%m-%d %H:%M:%S"),
                    "AQI": int(r["aqi"]),
                    "PM25": float(r["pm25"]),
                    "PM10": float(r["pm10"]),
                    "Temperature": float(r["temperature"]),
                    "Relative Humidity": float(r["relative_humidity"]),
                    "Pressure": float(r["pressure"]),
                    "source": r["source"],
                }
            )

        df = pd.DataFrame(records)
        df["Local Time"] = pd.to_datetime(df["Local Time"])
        df = df.sort_values("Local Time").drop_duplicates("Local Time")

        # Step 1: Equidistant hourly timestamps
        df = df.set_index("Local Time").asfreq("h")

        # Step 2: Remove outliers
        df.loc[df["AQI"] > 400, "AQI"] = np.nan
        df.loc[(df["PM25"] < 0) | (df["PM25"] > 1000), "PM25"] = np.nan
        df.loc[(df["PM10"] < 0) | (df["PM10"] > 1500), "PM10"] = np.nan

        # Step 3: Handle missing data (forward fill <= 1h)
        num_cols = ["AQI", "PM25", "PM10", "Temperature", "Relative Humidity", "Pressure"]
        df[num_cols] = df[num_cols].ffill(limit=1)
        df["source"] = df["source"].ffill(limit=1).fillna("openaq")
        df = df.dropna(subset=["PM25", "AQI"]).reset_index()
        df["AQI"] = df["AQI"].round().astype(int)
        df["Local Time"] = df["Local Time"].dt.strftime("%Y-%m-%d %H:%M:%S")

        os.makedirs(os.path.dirname(master_csv_path) or ".", exist_ok=True)
        df.to_csv(master_csv_path, index=False)

        # Save latest day CSV snapshot (`Dataset/openaq_daily/YYYY-MM-DD.csv`)
        os.makedirs(daily_dir, exist_ok=True)
        latest_day = df["Local Time"].iloc[-1][:10]
        df_day = df[df["Local Time"].str.startswith(latest_day)]
        daily_path = os.path.join(daily_dir, f"{latest_day}.csv")
        df_day.to_csv(daily_path, index=False)

        return {
            "saved_rows": len(df),
            "master_csv": master_csv_path,
            "daily_csv": daily_path,
        }

    def ingest_esp32_telemetry(self, payload: dict) -> dict:
        """Ingest a telemetry packet from the ESP32 (PMS7003 + BME280) node."""
        now_vn = datetime.now(VN_TZ)
        raw_ts = payload.get("timestamp") or payload.get("ts")
        if raw_ts:
            dt = pd.to_datetime(raw_ts)
            if dt.tzinfo is None:
                dt = dt.tz_localize(VN_TZ)
            else:
                dt = dt.astimezone(VN_TZ)
        else:
            dt = now_vn

        hour_ts = dt.replace(minute=0, second=0, microsecond=0).isoformat()
        pm25 = float(payload["pm25"])
        pm10 = float(payload.get("pm10", round(pm25 * 1.35, 1)))
        temperature = float(payload.get("temperature", payload.get("temp", 26.0)))
        rh = float(payload.get("relativeHumidity", payload.get("relative_humidity", payload.get("rh", 75.0))))
        pressure = float(payload.get("pressure", 1010.0))

        aqi = compute_aqi_from_pm(pm25, pm10)
        if aqi is None:
            raise ValueError("Invalid PM2.5 / PM10 values in telemetry payload.")

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO observations
                (timestamp, aqi, pm25, pm10, temperature, relative_humidity, pressure, source, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'esp32_sensor', ?)
                """,
                (
                    hour_ts,
                    int(aqi),
                    round(pm25, 1),
                    round(pm10, 1),
                    round(temperature, 1),
                    round(rh, 1),
                    round(pressure, 1),
                    now_vn.isoformat(),
                ),
            )

        self.export_collected_csv()
        return {
            "timestamp": hour_ts,
            "aqi": int(aqi),
            "pm25": round(pm25, 1),
            "pm10": round(pm10, 1),
            "temperature": round(temperature, 1),
            "relativeHumidity": round(rh, 1),
            "pressure": round(pressure, 1),
            "source": "esp32_sensor",
        }

    @staticmethod
    def is_airsense_payload(payload: dict) -> bool:
        """True when the payload follows the AirSense v1 or v2 telemetry contract."""
        return (
            isinstance(payload, dict)
            and payload.get("schemaVersion") in (1, 2)
            and ("values" in payload or "sensors" in payload)
        )

    def export_sensor_csv(self, csv_path: str = "Dataset/esp32_collected.csv") -> dict:
        """Export raw ESP32 sensor telemetry to a dedicated CSV without mixing with OpenAQ."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT recorded_at, device_id, sequence, temperature, relative_humidity,
                       co2_ppm, dust_estimate, pm10, pressure, transport
                FROM sensor_telemetry
                ORDER BY id ASC
                """
            ).fetchall()

        if not rows:
            return {"saved_rows": 0, "sensor_csv": csv_path}

        records = [
            {
                "Recorded At": r["recorded_at"],
                "Device ID": r["device_id"],
                "Sequence": r["sequence"],
                "Temperature": r["temperature"],
                "Relative Humidity": r["relative_humidity"],
                "CO2 ppm": r["co2_ppm"],
                "Dust Estimate": r["dust_estimate"],
                "PM10": r["pm10"],
                "Pressure": r["pressure"],
                "Transport": r["transport"],
            }
            for r in rows
        ]
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        pd.DataFrame(records).to_csv(csv_path, index=False)
        return {"saved_rows": len(records), "sensor_csv": csv_path}

    def ingest_airsense_telemetry(self, payload: dict, transport: str = "mqtt") -> dict:
        """Ingest an AirSense v1/v2 contract message into dedicated sensor tables.

        Raw sub-hourly readings (e.g., 30s cadence) are appended to `sensor_telemetry`
        and the latest device state (including per-sensor errors and brownout
        diagnostics) is updated in `devices`. Reference API data in `observations`
        is never overwritten so OpenAQ / Open-Meteo ground truth stays clean.
        """
        schema_version = payload.get("schemaVersion")
        if schema_version not in (1, 2):
            raise ValueError("Unsupported AirSense schemaVersion (expected 1 or 2).")
        device_id = str(payload.get("deviceId") or "").strip()
        if not device_id:
            raise ValueError("AirSense telemetry is missing deviceId.")

        values = payload.get("values")
        sensors = payload.get("sensors")
        if not isinstance(values, dict) and not isinstance(sensors, dict):
            raise ValueError("AirSense telemetry must contain 'values' or 'sensors'.")
        values = values if isinstance(values, dict) else {}
        sensors = sensors if isinstance(sensors, dict) else {}

        now_vn = datetime.now(VN_TZ)
        measured_at = payload.get("measuredAt")
        if measured_at and payload.get("timeQuality") == "SYNCED":
            dt = pd.to_datetime(measured_at, utc=True).astimezone(VN_TZ)
        else:
            dt = now_vn  # Unsynchronized node clock: use server receive time.
        recorded_at = dt.isoformat()
        hour_ts = dt.replace(minute=0, second=0, microsecond=0).isoformat()

        message_id = payload.get("messageId")
        with self._connect() as conn:
            prev = conn.execute(
                "SELECT last_message_id FROM devices WHERE device_id = ?", (device_id,)
            ).fetchone()
        if prev and message_id and prev["last_message_id"] == message_id:
            return {"status": "replay", "deviceId": device_id, "messageId": message_id}

        quality = dict(payload.get("quality") or {})
        errors = dict(payload.get("errors") or {})
        diagnostics = payload.get("diagnostics") or {}

        canonical: dict[str, float | int] = {}

        if sensors:
            for sensor_id, entry in sensors.items():
                if not isinstance(entry, dict):
                    continue
                status = entry.get("status")
                if status:
                    quality[sensor_id] = status
                err_code = entry.get("error")
                if err_code:
                    errors[sensor_id] = err_code
                elif sensor_id in errors and status == "VALID":
                    errors.pop(sensor_id, None)

                if status != "VALID":
                    continue
                channels = entry.get("channels") or {}
                if not isinstance(channels, dict):
                    continue
                for ch_name, ch_val in channels.items():
                    target = SENSOR_CHANNEL_REGISTRY.get(ch_name)
                    if target and target not in canonical and ch_val is not None:
                        canonical[target] = float(ch_val)

        # Fallback / v1 compatibility: read fixed `values` + `quality` when `sensors` is absent
        if not sensors and values:
            temperature = values.get("temperatureC")
            humidity = values.get("humidityPct")
            if "dht22" in quality or "scd40" in quality:
                temp_hum_sensor_valid = (
                    quality.get("dht22") == "VALID" or quality.get("scd40") == "VALID"
                )
            elif "sht30" in quality:
                temp_hum_sensor_valid = quality.get("sht30") == "VALID"
            else:
                temp_hum_sensor_valid = True

            if temp_hum_sensor_valid and temperature is not None:
                canonical["temperature"] = float(temperature)
            if temp_hum_sensor_valid and humidity is not None:
                canonical["relative_humidity"] = float(humidity)

            dust = values.get("dustEstimateUgM3")
            if quality.get("dust") == "VALID" and dust is not None:
                canonical["pm25"] = float(dust)

            co2_ppm = values.get("co2Ppm")
            if quality.get("scd40") == "VALID" and co2_ppm is not None:
                canonical["co2_ppm"] = float(co2_ppm)

        temp_val = round(float(canonical["temperature"]), 2) if "temperature" in canonical else None
        rh_val = round(float(canonical["relative_humidity"]), 2) if "relative_humidity" in canonical else None
        co2_val = int(round(float(canonical["co2_ppm"]))) if "co2_ppm" in canonical else None
        dust_val = round(float(canonical["pm25"]), 2) if "pm25" in canonical else None
        pm10_val = round(float(canonical["pm10"]), 2) if "pm10" in canonical else None
        pres_val = round(float(canonical["pressure"]), 2) if "pressure" in canonical else None

        has_valid_reading = any(
            v is not None for v in (temp_val, rh_val, co2_val, dust_val, pm10_val, pres_val)
        )

        telemetry_row = None
        if has_valid_reading:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO sensor_telemetry
                    (device_id, message_id, recorded_at, hour_timestamp, sequence,
                     temperature, relative_humidity, co2_ppm, dust_estimate, pm10, pressure,
                     quality_json, errors_json, sensors_json, transport)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        device_id,
                        message_id,
                        recorded_at,
                        hour_ts,
                        payload.get("sequence"),
                        temp_val,
                        rh_val,
                        co2_val,
                        dust_val,
                        pm10_val,
                        pres_val,
                        json.dumps(quality),
                        json.dumps(errors),
                        json.dumps(sensors),
                        transport,
                    ),
                )
            telemetry_row = {
                "deviceId": device_id,
                "recordedAt": recorded_at,
                "hourTimestamp": hour_ts,
                "temperature": temp_val,
                "relativeHumidity": rh_val,
                "co2Ppm": co2_val,
                "dustEstimate": dust_val,
                "pm10": pm10_val,
                "pressure": pres_val,
                "transport": transport,
            }

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO devices
                (device_id, last_seen, last_message_id, boot_id, sequence, time_quality,
                 report_interval_sec, temperature, relative_humidity, co2_ppm, dust_estimate,
                 quality_json, errors_json, sensors_json, diagnostics_json, transport)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    device_id,
                    now_vn.isoformat(),
                    message_id,
                    payload.get("bootId"),
                    payload.get("sequence"),
                    payload.get("timeQuality"),
                    payload.get("reportIntervalSec"),
                    round(temp_val, 1) if temp_val is not None else None,
                    round(rh_val, 1) if rh_val is not None else None,
                    co2_val,
                    round(dust_val, 1) if dust_val is not None else None,
                    json.dumps(quality),
                    json.dumps(errors),
                    json.dumps(sensors),
                    json.dumps(diagnostics),
                    transport,
                ),
            )

        if telemetry_row is not None:
            self.export_sensor_csv()
        return {
            "status": "ingested" if telemetry_row else "health_only",
            "deviceId": device_id,
            "messageId": message_id,
            "telemetry": telemetry_row,
        }

    def get_sensor_telemetry(
        self, device_id: str | None = None, limit: int = 200
    ) -> list[dict]:
        """Return recent raw sub-hourly readings from `sensor_telemetry`."""
        with self._connect() as conn:
            if device_id:
                rows = conn.execute(
                    """
                    SELECT id, device_id, message_id, recorded_at, hour_timestamp, sequence,
                           temperature, relative_humidity, co2_ppm, dust_estimate,
                           pm10, pressure, quality_json, errors_json, sensors_json, transport
                    FROM sensor_telemetry
                    WHERE device_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (device_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, device_id, message_id, recorded_at, hour_timestamp, sequence,
                           temperature, relative_humidity, co2_ppm, dust_estimate,
                           pm10, pressure, quality_json, errors_json, sensors_json, transport
                    FROM sensor_telemetry
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()

        return [
            {
                "id": r["id"],
                "deviceId": r["device_id"],
                "messageId": r["message_id"],
                "recordedAt": r["recorded_at"],
                "hourTimestamp": r["hour_timestamp"],
                "sequence": r["sequence"],
                "temperature": r["temperature"],
                "relativeHumidity": r["relative_humidity"],
                "co2Ppm": r["co2_ppm"],
                "dustEstimate": r["dust_estimate"],
                "pm10": r["pm10"],
                "pressure": r["pressure"],
                "quality": json.loads(r["quality_json"] or "{}"),
                "errors": json.loads(r["errors_json"] or "{}"),
                "sensors": json.loads(r["sensors_json"] or "{}"),
                "transport": r["transport"],
            }
            for r in reversed(rows)
        ]

    def get_fused_readings(
        self, hours: int = 48, device_id: str | None = None
    ) -> list[dict]:
        """Read-time fusion: overlay hourly-averaged sensor readings onto API `observations`.

        Leaves `observations` untouched in SQLite while returning a 7-channel hourly series
        suitable for AI forecasting or sensor-vs-API comparison.
        """
        base = self.get_historical_readings(hours=hours)
        if not base:
            return base

        min_hour = base[0]["timestamp"]
        with self._connect() as conn:
            if device_id:
                agg_rows = conn.execute(
                    """
                    SELECT hour_timestamp,
                           AVG(temperature) AS avg_temp,
                           AVG(relative_humidity) AS avg_rh,
                           AVG(dust_estimate) AS avg_dust,
                           AVG(pm10) AS avg_pm10,
                           AVG(pressure) AS avg_pressure
                    FROM sensor_telemetry
                    WHERE device_id = ? AND hour_timestamp >= ?
                    GROUP BY hour_timestamp
                    """,
                    (device_id, min_hour),
                ).fetchall()
            else:
                agg_rows = conn.execute(
                    """
                    SELECT hour_timestamp,
                           AVG(temperature) AS avg_temp,
                           AVG(relative_humidity) AS avg_rh,
                           AVG(dust_estimate) AS avg_dust,
                           AVG(pm10) AS avg_pm10,
                           AVG(pressure) AS avg_pressure
                    FROM sensor_telemetry
                    WHERE hour_timestamp >= ?
                    GROUP BY hour_timestamp
                    """,
                    (min_hour,),
                ).fetchall()

        by_hour = {r["hour_timestamp"]: r for r in agg_rows}
        fused = []
        for item in base:
            row = dict(item)
            agg = by_hour.get(row["timestamp"])
            if agg is not None:
                if agg["avg_temp"] is not None:
                    row["temperature"] = round(float(agg["avg_temp"]), 1)
                if agg["avg_rh"] is not None:
                    row["relativeHumidity"] = round(float(agg["avg_rh"]), 1)
                if agg["avg_pressure"] is not None:
                    row["pressure"] = round(float(agg["avg_pressure"]), 1)
                if agg["avg_dust"] is not None:
                    pm25 = round(float(agg["avg_dust"]), 1)
                    pm10 = (
                        round(float(agg["avg_pm10"]), 1)
                        if agg["avg_pm10"] is not None
                        else round(pm25 * 1.35, 1)
                    )
                    aqi = compute_aqi_from_pm(pm25, pm10)
                    row["pm25"] = pm25
                    row["pm10"] = pm10
                    if aqi is not None:
                        row["aqi"] = int(aqi)
                    row["source"] = "esp32_sensor"
                else:
                    if agg["avg_pm10"] is not None:
                        row["pm10"] = round(float(agg["avg_pm10"]), 1)
                    row["source"] = "esp32_fused"
            fused.append(row)
        return fused

    def get_devices(self) -> list[dict]:
        """Return registered edge devices with online, fault, and brownout diagnostics."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM devices ORDER BY device_id").fetchall()
        now_vn = datetime.now(VN_TZ)
        devices = []
        for r in rows:
            last_seen = datetime.fromisoformat(r["last_seen"])
            interval = int(r["report_interval_sec"] or 60)
            age_sec = (now_vn - last_seen).total_seconds()
            quality_map = json.loads(r["quality_json"] or "{}")
            errors_map = json.loads(r["errors_json"] or "{}")
            sensors_map = json.loads(r["sensors_json"] or "{}")
            diagnostics = json.loads(r["diagnostics_json"] or "{}")
            faulty_sensors = [
                {
                    "sensor": sensor_id,
                    "status": status,
                    "error": errors_map.get(sensor_id),
                }
                for sensor_id, status in quality_map.items()
                if status in ("INVALID", "UNAVAILABLE")
            ]
            devices.append(
                {
                    "deviceId": r["device_id"],
                    "online": age_sec <= max(90, interval * 3),
                    "lastSeen": r["last_seen"],
                    "secondsSinceLastSeen": int(age_sec),
                    "bootId": r["boot_id"],
                    "sequence": r["sequence"],
                    "timeQuality": r["time_quality"],
                    "reportIntervalSec": interval,
                    "temperature": r["temperature"],
                    "relativeHumidity": r["relative_humidity"],
                    "co2Ppm": r["co2_ppm"],
                    "dustEstimate": r["dust_estimate"],
                    "quality": quality_map,
                    "errors": errors_map,
                    "sensors": sensors_map,
                    "diagnostics": diagnostics,
                    "faultySensors": faulty_sensors,
                    "transport": r["transport"],
                }
            )
        return devices

    def get_historical_readings(self, hours: int = 168) -> list[dict]:
        """Return the last `hours` observations formatted for the React frontend."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT timestamp, aqi, pm25, pm10, temperature, relative_humidity, pressure, source
                FROM observations
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (int(hours),),
            ).fetchall()

        out = []
        for r in reversed(rows):
            out.append(
                {
                    "timestamp": r["timestamp"],
                    "aqi": int(r["aqi"]),
                    "pm25": float(r["pm25"]),
                    "pm10": float(r["pm10"]),
                    "temperature": float(r["temperature"]),
                    "relativeHumidity": float(r["relative_humidity"]),
                    "pressure": float(r["pressure"]),
                    "source": r["source"],
                }
            )
        return out

    def get_current_reading(self) -> dict | None:
        rows = self.get_historical_readings(hours=1)
        return rows[-1] if rows else None

    def record_forecast(self, forecast: dict) -> None:
        now_iso = datetime.now(VN_TZ).isoformat()
        target_ts = (
            datetime.now(VN_TZ).replace(minute=0, second=0, microsecond=0)
            + timedelta(hours=int(forecast["horizon"]))
        ).isoformat()
        ci = forecast.get("confidence_interval", [0, 0])
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO forecasts
                (issued_at, target_timestamp, horizon, model_used, predicted_aqi, ci_low, ci_high, peak_prob)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    target_ts,
                    int(forecast["horizon"]),
                    str(forecast["model_used"]),
                    int(forecast["predicted_aqi"]),
                    int(ci[0]),
                    int(ci[1]),
                    forecast.get("peak_probability"),
                ),
            )

    def get_alerts(self, latest_forecast: dict | None = None, limit: int = 10) -> list[dict]:
        """Generate chronological alerts from hardware faults, brownouts, high-AQI spikes, and peak forecasts."""
        history = self.get_historical_readings(hours=168)
        alerts = []

        for dev in self.get_devices():
            if not dev.get("online"):
                mins = max(1, int(dev.get("secondsSinceLastSeen", 0) // 60))
                alerts.append(
                    {
                        "id": f"alert-offline-{dev['deviceId']}",
                        "type": "device_offline",
                        "message": (
                            f"{dev['deviceId']}: Edge node is OFFLINE "
                            f"(last seen {mins}m ago)"
                        ),
                        "aqiValue": None,
                        "timestamp": dev["lastSeen"],
                    }
                )
                continue

            diag = dev.get("diagnostics") or {}
            brownout_count = int(diag.get("brownoutCount") or 0)
            if diag.get("resetReason") == "BROWNOUT" or brownout_count > 0:
                alerts.append(
                    {
                        "id": f"alert-brownout-{dev['deviceId']}",
                        "type": "hardware_brownout",
                        "message": (
                            f"{dev['deviceId']}: Brownout reset detected "
                            f"(last: {diag.get('resetReason', 'UNKNOWN')}, total: {brownout_count}) — "
                            f"check USB cable or external 5V power supply"
                        ),
                        "aqiValue": None,
                        "timestamp": dev["lastSeen"],
                    }
                )
            for fs in dev.get("faultySensors") or []:
                sensor_label = str(fs["sensor"]).upper()
                err_suffix = f" ({fs['error']})" if fs.get("error") else ""
                alerts.append(
                    {
                        "id": f"alert-sensor-{dev['deviceId']}-{fs['sensor']}",
                        "type": "sensor_fault",
                        "message": (
                            f"{dev['deviceId']}: Sensor {sensor_label} is "
                            f"{fs['status']}{err_suffix}"
                        ),
                        "aqiValue": None,
                        "timestamp": dev["lastSeen"],
                    }
                )

        if latest_forecast and (
            latest_forecast.get("predicted_aqi", 0) >= 200
            or latest_forecast.get("is_peak_warning")
        ):
            alerts.append(
                {
                    "id": "alert-live-forecast",
                    "type": "forecast_high",
                    "message": (
                        f"Forecast AQI ≥ 200 ({latest_forecast['model_used']}) — "
                        f"Very Unhealthy expected at t+{latest_forecast['horizon']}h"
                    ),
                    "aqiValue": int(latest_forecast["predicted_aqi"]),
                    "timestamp": datetime.now(VN_TZ).isoformat(),
                }
            )

        spikes = [p for p in history if p["aqi"] >= 165]
        for idx, pt in enumerate(reversed(spikes[-limit:])):
            aqi_val = int(pt["aqi"])
            if aqi_val >= 300:
                a_type = "hazardous"
                msg = f"AQI reached Hazardous level ({pt['source']})"
            elif aqi_val >= 200:
                a_type = "very_unhealthy"
                msg = f"AQI reached Very Unhealthy level ≥ 200 ({pt['source']})"
            else:
                a_type = "forecast_high"
                msg = f"Elevated Unhealthy AQI regime detected ({pt['source']})"
            alerts.append(
                {
                    "id": f"alert-obs-{idx}-{pt['timestamp']}",
                    "type": a_type,
                    "message": msg,
                    "aqiValue": aqi_val,
                    "timestamp": pt["timestamp"],
                }
            )

        return alerts[:limit]
