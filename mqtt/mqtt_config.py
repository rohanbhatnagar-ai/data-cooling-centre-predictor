import os


MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "cooling/sensors")
MQTT_PUBLISH_INTERVAL_SECONDS = float(os.getenv("MQTT_PUBLISH_INTERVAL_SECONDS", "300"))