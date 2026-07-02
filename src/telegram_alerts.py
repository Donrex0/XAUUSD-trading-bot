import requests
import yaml
from pathlib import Path


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class TelegramAlerts:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = load_config(config_path)

        telegram_cfg = self.config.get("telegram", {})

        self.enabled = telegram_cfg.get("enabled", False)
        self.bot_token = telegram_cfg.get("bot_token", "")
        self.chat_id = telegram_cfg.get("chat_id", "")

    def send(self, message: str) -> bool:
        if not self.enabled:
            print(f"[TELEGRAM DISABLED] {message}")
            return False

        if not self.bot_token or not self.chat_id:
            print("Telegram token/chat_id missing.")
            return False

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"

        payload = {
            "chat_id": self.chat_id,
            "text": message,
            "parse_mode": "HTML",
        }

        try:
            response = requests.post(url, data=payload, timeout=10)

            if response.status_code != 200:
                print(f"Telegram error: {response.text}")
                return False

            return True

        except Exception as e:
            print(f"Telegram send failed: {e}")
            return False

    def bot_started(self):
        return self.send("🤖 XAUUSD AI Bot started.")

    def bot_stopped(self):
        return self.send("🛑 XAUUSD AI Bot stopped.")

    def no_trade(self, reason: str):
        return self.send(f"⏸ No trade: {reason}")

    def signal_detected(
        self,
        signal: int,
        confidence: float,
        score: float,
        time_value,
    ):
        direction = "BUY" if signal == 1 else "SELL"

        return self.send(
            f"📡 Signal detected\n"
            f"Direction: <b>{direction}</b>\n"
            f"Time: {time_value}\n"
            f"Confidence: {confidence:.4f}\n"
            f"Signal score: {score:.4f}"
        )

    def trade_approved(
        self,
        signal: int,
        entry: float,
        sl: float,
        tp: float,
        lot: float,
    ):
        direction = "BUY" if signal == 1 else "SELL"

        return self.send(
            f"✅ Trade approved\n"
            f"Direction: <b>{direction}</b>\n"
            f"Entry: {entry:.2f}\n"
            f"SL: {sl:.2f}\n"
            f"TP: {tp:.2f}\n"
            f"Lot: {lot}"
        )

    def trade_rejected(self, reason: str):
        return self.send(f"❌ Trade rejected: {reason}")

    def error(self, error_message: str):
        return self.send(f"⚠️ Bot error:\n{error_message}")


if __name__ == "__main__":
    alerts = TelegramAlerts()
    alerts.bot_started()