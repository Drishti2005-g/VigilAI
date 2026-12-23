
import os
import hmac
import threading
from datetime import datetime
from urllib.parse import urlparse

import requests

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

LOCATION_ACCESS_KEY = os.getenv("LOCATION_ACCESS_KEY")
LOCATION_SERVER_URL = os.getenv("LOCATION_SERVER_URL", "").rstrip("/")

_last_stage = 0
_stage_lock = threading.Lock()


def get_latest_location():
    """Fetch the latest fresh location from the protected location server."""
    if not LOCATION_ACCESS_KEY or not LOCATION_SERVER_URL:
        print("Location unavailable: location settings are missing.")
        return None

    # Only allow HTTPS tunnel URLs, not arbitrary destinations.
    parsed = urlparse(LOCATION_SERVER_URL)
    if parsed.scheme != "https" or not parsed.hostname:
        print("Location unavailable: server URL must use HTTPS.")
        return None

    try:
        response = requests.get(
            f"{LOCATION_SERVER_URL}/latest-location",
            headers={"Authorization": f"Bearer {LOCATION_ACCESS_KEY}"},
            timeout=5,
        )

        if response.status_code != 200:
            print("Location unavailable: no fresh location was returned.")
            return None

        data = response.json()
        if not data.get("available"):
            return None

        maps_url = data.get("maps_url")
        if not isinstance(maps_url, str):
            return None

        # Accept only Google Maps links returned by our location server.
        maps = urlparse(maps_url)
        if maps.scheme != "https" or maps.hostname != "www.google.com":
            return None

        return maps_url

    except (requests.RequestException, ValueError) as exc:
        print(f"Could not retrieve location: {exc}")
        return None


def _send_critical_message():
    if not BOT_TOKEN:
        print("Telegram alert skipped: bot token is missing.")
        return

    # Location lookup happens in this background thread, not the camera loop.
    location_url = get_latest_location()

    timestamp = datetime.now().astimezone().strftime(
        "%d-%m-%Y %I:%M:%S %p %Z"
    )
    location_text = location_url or "Location unavailable"

    message = (
        "🚨 VIGILAI CRITICAL SAFETY ALERT 🚨\n\n"
        "Critical drowsiness (Stage 3) has been confirmed.\n"
        "Please contact the driver and check their safety.\n\n"
        f"Time: {timestamp}\n"
        f"Driver location: {location_text}"
    )

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

    try:
        response = requests.post(
            url,
            json={"chat_id": CHAT_ID, "text": message},
            timeout=10,
        )
        response.raise_for_status()

        if response.json().get("ok"):
            print("Critical Telegram alert sent.")
        else:
            print("Telegram rejected the alert.")

    except (requests.RequestException, ValueError) as exc:
        print(f"Telegram alert failed: {exc}")


def update_stage(stage):
    global _last_stage

    should_send = False

    with _stage_lock:
        if stage == 3 and _last_stage != 3:
            should_send = True
        _last_stage = stage

    if should_send:
        worker = threading.Thread(
            target=_send_critical_message,
            daemon=True,
        )
        worker.start()



if __name__ == "__main__":
    print("Testing the Stage 3 Telegram notification...")
    _send_critical_message()
    print("Test finished.")
