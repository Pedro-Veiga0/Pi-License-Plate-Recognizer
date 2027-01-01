# Pi-License-Plate-Recognizer 🚘
A Python script for automatic gate control using a custom YOLO26n NCNN detector and `fast-plate-ocr` to recognize car license plates in real time, powered by a Raspberry Pi 5.

# Features
- Detects license plates with a custom YOLO26n NCNN model (`best_ncnn_model`, `640×640`) and reads them with `fast-plate-ocr` (`cct-xs-v1-global-model`)
- Threaded RTSP reader over TCP for low-latency frame capture
- Lightweight motion gate to keep CPU usage and temperatures low when idle
- Multi-frame voting and trigger cooldown to prevent false or repeated openings
- Controls a GPIO relay automatically and integrates with a Telegram Bot for notifications and remote actions
- Stores all sensitive configuration (bot token, chat IDs, RTSP URL, allowed plates) in a local `.env` file

# Project Files
| File | Description |
|------|-------------|
| `gate_bot.py` | Main 24/7 script (threaded RTSP capture, motion gate, NCNN detector + OCR, GPIO relay, and Telegram Bot) |
| `best_ncnn_model/` | Custom-trained YOLO26n license plate detector exported to NCNN |
| `.env.example` | Template for local environment variables (`cp .env.example .env`) |

# Quick Start
Copy `.env.example` to `.env`, fill in your values, and run:
```bash
cp .env.example .env
python gate_bot.py            # run normally
python gate_bot.py --test 10  # 10s live RTSP test (no GPIO, no Telegram)
```

# Telegram Bot 🤖
Receive real-time notifications every time the gate is opened via license plate recognition, and manage the Pi remotely:

- Commands:
  - `/open`: Open the gate remotely
  - `/status`: Receive Raspberry Pi hardware info and live ALPR metrics
  - `/reboot`: Automatically reboot the Pi

Supports both private and group chats.

# Extra Features
- **systemd service**: Starts `gate_bot.py` automatically on boot and restarts it on failure
- **Reboot reason detection**: Telegram startup notifications report why the Pi restarted (auto-update, manual Telegram/SSH reboot, power loss, crash, or service-only restart)
- **Tailscale**: Secure remote SSH and VNC access to the Raspberry Pi from anywhere without opening router ports
- **Daily auto-update cronjob**: Runs every day at `04:00` to check for system updates, install them automatically, and reboot if required
