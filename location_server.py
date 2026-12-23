
import os
import hmac
import time
from datetime import datetime, timezone
from threading import Lock

from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

ACCESS_KEY = os.getenv("LOCATION_ACCESS_KEY")

_location = None
_location_lock = Lock()

PAGE = """
<!doctype html>
<html lang="en">
<head>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>VigilAI Location Sharing</title>
</head>
<body style="font-family:Arial,sans-serif;max-width:500px;margin:40px auto;padding:20px">
    <h2>📍 VigilAI Location Sharing</h2>
    <p id="status">Checking access...</p>
    <p>Keep this page open while VigilAI is running.</p>

    <script>
    const statusText = document.getElementById("status");
    const key = decodeURIComponent(location.hash.slice(1));

    // The fragment after # is not sent in HTTP requests.
    // Never put the access key in a query parameter.
    if (!key) {
        statusText.textContent =
            "Private access key missing. Open your private sharing link.";
    } else if (!navigator.geolocation) {
        statusText.textContent = "Geolocation is not supported.";
    } else {
        navigator.geolocation.watchPosition(async (position) => {
            const { latitude, longitude, accuracy } = position.coords;

            try {
                const response = await fetch("/location", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json",
                        "Authorization": "Bearer " + key
                    },
                    body: JSON.stringify({
                        latitude,
                        longitude,
                        accuracy,
                        timestamp: position.timestamp
                    })
                });

                if (!response.ok) throw new Error("Upload failed");

                statusText.textContent =
                    `Location sharing active. Accuracy: about ${Math.round(accuracy)} m`;
            } catch (error) {
                statusText.textContent =
                    "Could not send location. Check the server and access key.";
            }
        }, (error) => {
            statusText.textContent = "Location unavailable: " + error.message;
        }, {
            enableHighAccuracy: true,
            maximumAge: 5000,
            timeout: 15000
        });
    }
    </script>
</body>
</html>
"""


def authorized():
    if not ACCESS_KEY:
        return False

    supplied = request.headers.get("Authorization", "")
    expected = f"Bearer {ACCESS_KEY}"

    return hmac.compare_digest(supplied, expected)


@app.get("/")
def home():
    return render_template_string(PAGE)


@app.post("/location")
def receive_location():
    global _location

    if not authorized():
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json(silent=True) or {}

    try:
        latitude = float(data["latitude"])
        longitude = float(data["longitude"])
        accuracy = float(data["accuracy"])
        browser_timestamp = float(data["timestamp"]) / 1000

        if not (
            -90 <= latitude <= 90
            and -180 <= longitude <= 180
            and 0 <= accuracy <= 100000
        ):
            raise ValueError("Invalid coordinates or accuracy")

        now = time.time()
        age_seconds = now - browser_timestamp

        if age_seconds < -60 or age_seconds > 60:
            return jsonify({"error": "Stale location"}), 400

        with _location_lock:
            _location = {
                "latitude": latitude,
                "longitude": longitude,
                "accuracy_m": accuracy,
                "received_at": now,
            }

        return jsonify({"ok": True})

    except (KeyError, TypeError, ValueError, OverflowError):
        return jsonify({"error": "Invalid location data"}), 400


@app.get("/latest-location")
def latest_location():
    if not authorized():
        return jsonify({"error": "Unauthorized"}), 401

    with _location_lock:
        location = dict(_location) if _location else None

    if location is None:
        return jsonify({"available": False}), 404

    age = time.time() - location["received_at"]

    if age > 600:
        return jsonify({"available": False, "reason": "stale"}), 404

    return jsonify({
        "available": True,
        **location,
        "maps_url": (
            "https://www.google.com/maps?q="
            f"{location['latitude']},{location['longitude']}"
        ),
    })


if __name__ == "__main__":
    if not ACCESS_KEY:
        raise RuntimeError(
            "LOCATION_ACCESS_KEY is missing. Set it in this terminal first."
        )

    app.run(host="127.0.0.1", port=5000, debug=False)
