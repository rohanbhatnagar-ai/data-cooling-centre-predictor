import json
import logging
import time
from datetime import datetime, timedelta, timezone

from ml.config import SAMPLE_INTERVAL_MINUTES
from mqtt.mqtt_config import (
    MQTT_HOST,
    MQTT_PORT,
    MQTT_PUBLISH_INTERVAL_SECONDS,
    MQTT_TOPIC,
)
from mqtt.sensor_simulator import generate_reading

logger = logging.getLogger(__name__)


def publish_loop(interval_seconds: float = MQTT_PUBLISH_INTERVAL_SECONDS) -> None:
    if interval_seconds <= 0:
        raise ValueError("MQTT publish interval must be greater than zero")

    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        raise RuntimeError("paho-mqtt is required to publish sensor readings") from exc

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
    client.loop_start()
    try:
        sample_timestamp = datetime.now(timezone.utc)
        while True:
            reading = generate_reading(timestamp=sample_timestamp)
            sample_timestamp += timedelta(minutes=SAMPLE_INTERVAL_MINUTES)
            result = client.publish(MQTT_TOPIC, json.dumps(reading), qos=1)
            if result.rc != mqtt.MQTT_ERR_SUCCESS:
                logger.error("MQTT publish failed with result code %s", result.rc)
            else:
                logger.info("Published synthetic sensor reading at %s", reading["timestamp"])
            time.sleep(interval_seconds)
    except KeyboardInterrupt:
        logger.info("Stopping synthetic MQTT publisher")
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    publish_loop()