
import os
import requests

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

if not TOKEN:
    raise RuntimeError(
        "Bot token is missing. Set TELEGRAM_BOT_TOKEN in the PyCharm terminal."
    )

url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"

payload = {
    "chat_id": CHAT_ID,
    "text": (
        "🧪 VigilAI Test Notification\n\n"
        "Telegram integration is working!\n"
        "This is a test message from the VigilAI Python project."
    ),
}

response = requests.post(url, json=payload, timeout=15)
response.raise_for_status()

result = response.json()

if result.get("ok"):
    print("Message sent successfully!")
else:
    print("Telegram API error:", result)
