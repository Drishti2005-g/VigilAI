
import os
import requests

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

if not TOKEN:
    raise RuntimeError(
        "Telegram bot token not found. Set TELEGRAM_BOT_TOKEN in the terminal."
    )

url = f"https://api.telegram.org/bot{TOKEN}/getUpdates"

response = requests.get(url, timeout=15)
response.raise_for_status()

data = response.json()

if not data.get("ok"):
    raise RuntimeError("Telegram API request failed.")

print("Bot connection successful!")

for update in data.get("result", []):
    message = update.get("message", {})
    chat = message.get("chat", {})
    if chat.get("type") in ("group", "supergroup"):
        print("Group title:", chat.get("title"))
        print("Group chat ID:", chat.get("id"))
