import os
from pathlib import Path

# Must be set BEFORE importing cv2 / gpiozero
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
os.environ.setdefault("GPIOZERO_PIN_FACTORY", "rpigpio")


def load_dotenv_file(env_path: Path) -> None:
    """Minimal zero-dependency .env loader (does not overwrite existing env vars)."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


load_dotenv_file(Path(__file__).resolve().parent / ".env")

import argparse
import asyncio
import logging
import platform
import subprocess
import threading
from collections import deque
from datetime import datetime
from time import monotonic, sleep, time

import cv2
import numpy as np
import onnxruntime as ort
import psutil
from fast_alpr.default_detector import DefaultDetector
from fast_alpr.default_ocr import DefaultOCR
from gpiozero import LED
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes
from ultralytics import YOLO


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
# Silence noisy Telegram HTTP polling logs (also keeps bot token out of logs)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


# ============================================================
# CONFIGURATION (loaded from .env / environment variables)
# ============================================================

def _parse_int_set(env_key: str) -> set[int]:
    raw = os.environ.get(env_key, "")
    result: set[int] = set()
    for item in raw.split(","):
        item = item.strip()
        if item:
            result.add(int(item))
    return result


def _parse_plate_set(env_key: str) -> set[str]:
    raw = os.environ.get(env_key, "")
    result: set[str] = set()
    for item in raw.split(","):
        cleaned = "".join(ch for ch in item.strip().upper() if ch.isalnum())
        if cleaned:
            result.add(cleaned)
    return result


BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
AUTHORIZED_CHAT_IDS = _parse_int_set("AUTHORIZED_CHAT_IDS")
NOTIFY_CHAT_IDS = _parse_int_set("NOTIFY_CHAT_IDS")
RTSP_URL = os.environ.get("RTSP_URL", "").strip()
ALLOWED_PLATES = _parse_plate_set("ALLOWED_PLATES")

GPIO_PIN = 17

# Detector backend:
#   "ncnn"          -> your custom Kaggle YOLO26n NCNN model (640x640, ~15.5 FPS)
#   "yolo-v9-t-384" -> fast-alpr ONNX detector (384x384, ~17.5 FPS)
#   "yolo-v9-t-256" -> fast-alpr ONNX detector (256x256, ~39 FPS)
DETECTOR_BACKEND = os.environ.get("DETECTOR_BACKEND", "ncnn").strip()
NCNN_MODEL_PATH = str(Path(__file__).resolve().parent / "best_ncnn_model")
NCNN_IMGSZ = 640
DETECT_CONF = float(os.environ.get("DETECT_CONF", "0.25"))
MIN_PLATE_WIDTH_PX = 40
CROP_PADDING_RATIO = 0.05

# OCR & decision logic
OCR_MODEL = "cct-xs-v1-global-model"
OCR_CONFIDENCE_THRESHOLD = 0.80
VOTES_REQUIRED = 2           # same allowed plate must be read N times...
VOTE_WINDOW = 3.0            # ...within this many seconds
TRIGGER_COOLDOWN = 170       # min seconds between automatic gate openings
PLATE_SEEN_COOLDOWN = 60     # suppress duplicate logs for a parked car

# Motion gate & stream robustness
MOTION_SIZE = (160, 90)
MOTION_DIFF_THRESH = 22      # pixel intensity delta (0-255)
MOTION_MIN_RATIO = 0.008     # 0.8% of pixels changed -> motion
MOTION_HOLD_SECONDS = 5.0    # keep full-speed ALPR active this long after motion
IDLE_FALLBACK_SECONDS = 2.0  # still run 1 check every 2s when idle
FRAME_STALE_SECONDS = 3.0    # ignore frames older than this
RECONNECT_DELAY = 5.0

# Reboot reason detection
REBOOT_REASON_FILE = Path(__file__).resolve().parent / ".reboot_reason"
REBOOT_UPTIME_THRESHOLD_SECONDS = 180.0


# ============================================================
# RUNTIME STATE
# ============================================================

relay = None
relay_lock = threading.Lock()
last_trigger_time = 0.0
recently_seen_plates: dict[str, float] = {}
plate_votes: dict[str, deque[float]] = {}

metrics = {
    "infer_ms": 0.0,
    "active_fps": 0.0,
    "motion_active": False,
    "frames_read": 0,
    "frames_inferred": 0,
}


# ============================================================
# GPIO
# ============================================================

def init_gpio():
    global relay
    relay = LED(GPIO_PIN, active_high=False)  # active LOW relay board
    relay.off()
    logging.info(f"GPIO{GPIO_PIN} initialized (active LOW)")


def relay_pulse(seconds: float = 1.0):
    """Activate relay for the specified number of seconds, always releasing after."""
    with relay_lock:
        if relay is None:
            logging.warning("Relay pulse requested but GPIO is not initialized")
            return
        logging.info(f"Activating relay GPIO{GPIO_PIN} for {seconds:.1f}s")
        relay.on()
        try:
            sleep(seconds)
        finally:
            relay.off()
        logging.info("Relay released")


def cleanup_gpio():
    try:
        if relay is not None:
            relay.off()
            relay.close()
            logging.info("GPIO cleaned up")
    except Exception:
        logging.exception("GPIO cleanup failed")


# ============================================================
# DETECTOR & OCR
# ============================================================

class PlatePipeline:
    """Fast license-plate detector (NCNN or ONNX) + fast-plate-ocr (ONNX)."""

    def __init__(self, backend: str = DETECTOR_BACKEND):
        self.backend = backend

        # Configure ONNX Runtime for Pi 5 (4 Cortex-A76 cores)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1

        if backend == "ncnn":
            logging.info(f"Loading NCNN detector: {NCNN_MODEL_PATH} (imgsz={NCNN_IMGSZ})")
            self.ncnn_model = YOLO(NCNN_MODEL_PATH, task="detect")
            self.onnx_detector = None
        elif backend in ("yolo-v9-t-384", "yolo-v9-t-256"):
            model_name = f"{backend}-license-plate-end2end"
            logging.info(f"Loading fast-alpr ONNX detector: {model_name}")
            self.ncnn_model = None
            self.onnx_detector = DefaultDetector(
                model_name=model_name,
                conf_thresh=DETECT_CONF,
                providers=["CPUExecutionProvider"],
                sess_options=so,
            )
        else:
            raise ValueError(f"Unsupported DETECTOR_BACKEND: {backend}")

        logging.info(f"Loading OCR model: {OCR_MODEL}")
        self.ocr = DefaultOCR(
            hub_ocr_model=OCR_MODEL,
            providers=["CPUExecutionProvider"],
            sess_options=so,
        )

    def detect_boxes(self, frame: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        h, w = frame.shape[:2]
        boxes: list[tuple[int, int, int, int, float]] = []

        if self.ncnn_model is not None:
            results = self.ncnn_model.predict(
                frame,
                imgsz=NCNN_IMGSZ,
                conf=DETECT_CONF,
                verbose=False,
            )
            if results and results[0].boxes is not None:
                xyxy = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), conf in zip(xyxy, confs):
                    boxes.append((int(x1), int(y1), int(x2), int(y2), float(conf)))
        else:
            detections = self.onnx_detector.predict(frame)
            for det in detections:
                bb = det.bounding_box
                boxes.append((int(bb.x1), int(bb.y1), int(bb.x2), int(bb.y2), float(det.confidence)))

        # Clamp and filter tiny boxes
        valid: list[tuple[int, int, int, int, float]] = []
        for x1, y1, x2, y2, conf in boxes:
            bw = x2 - x1
            bh = y2 - y1
            if bw < MIN_PLATE_WIDTH_PX or bh <= 0:
                continue
            pad_x = int(bw * CROP_PADDING_RATIO)
            pad_y = int(bh * CROP_PADDING_RATIO)
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(w, x2 + pad_x)
            y2 = min(h, y2 + pad_y)
            if x2 > x1 and y2 > y1:
                valid.append((x1, y1, x2, y2, conf))
        return valid

    def predict(self, frame: np.ndarray) -> list[tuple[str, float, float]]:
        """Returns list of (plate_text, ocr_confidence, det_confidence)."""
        boxes = self.detect_boxes(frame)
        if not boxes:
            return []

        results: list[tuple[str, float, float]] = []
        for x1, y1, x2, y2, det_conf in boxes:
            crop = frame[y1:y2, x1:x2]
            ocr_res = self.ocr.predict(crop)
            if ocr_res is None:
                continue
            plate_text = "".join(ch for ch in ocr_res.text.upper() if ch.isalnum())
            if plate_text:
                results.append((plate_text, float(ocr_res.confidence), det_conf))
        return results


# ============================================================
# THREADED RTSP READER (ZERO BUFFER LAG)
# ============================================================

class RTSPReader:
    """Continuously drains RTSP frames on a background thread so ALPR always gets the latest frame."""

    def __init__(self, url: str):
        self.url = url
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id: int = 0
        self._frame_ts: float = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=3.0)

    def _open_camera(self) -> cv2.VideoCapture | None:
        while not self._stop.is_set():
            logging.info("Trying to connect to camera...")
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                logging.info(f"Camera connected ({w}x{h} @ {fps:.1f} FPS)")
                return cap
            cap.release()
            logging.warning(f"Camera not available, retrying in {RECONNECT_DELAY:.0f}s...")
            self._stop.wait(RECONNECT_DELAY)
        return None

    def _run(self):
        cap = self._open_camera()
        while not self._stop.is_set() and cap is not None:
            ret, frame = cap.read()
            if not ret or frame is None:
                logging.warning("Failed to grab frame, reconnecting...")
                cap.release()
                self._stop.wait(1.0)
                cap = self._open_camera()
                continue
            now = monotonic()
            with self._lock:
                self._frame = frame
                self._frame_id += 1
                self._frame_ts = now
            metrics["frames_read"] += 1
        if cap is not None:
            cap.release()

    def get_latest(self, last_id: int) -> tuple[np.ndarray | None, int, float]:
        with self._lock:
            if self._frame is None or self._frame_id == last_id:
                return None, last_id, 0.0
            return self._frame, self._frame_id, self._frame_ts


# ============================================================
# MOTION DETECTOR (< 0.5 ms per frame)
# ============================================================

class MotionGate:
    def __init__(self):
        self._prev: np.ndarray | None = None
        self._active_until: float = 0.0
        self._last_fallback: float = 0.0

    def should_infer(self, frame: np.ndarray, now: float) -> tuple[bool, bool]:
        """Returns (should_run_alpr, motion_detected)."""
        small = cv2.resize(frame, MOTION_SIZE, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if self._prev is not None:
            diff = cv2.absdiff(self._prev, gray)
            changed_ratio = float(np.count_nonzero(diff > MOTION_DIFF_THRESH)) / diff.size
            if changed_ratio >= MOTION_MIN_RATIO:
                self._active_until = now + MOTION_HOLD_SECONDS
        else:
            # Always run on the very first frame
            self._active_until = now + MOTION_HOLD_SECONDS

        self._prev = gray

        if now <= self._active_until:
            return True, True

        if (now - self._last_fallback) >= IDLE_FALLBACK_SECONDS:
            self._last_fallback = now
            return True, False

        return False, False


# ============================================================
# TELEGRAM HELPERS & COMMANDS
# ============================================================

def authorized(update: Update) -> bool:
    if update.effective_chat is None:
        return False
    chat_id = update.effective_chat.id
    if chat_id not in AUTHORIZED_CHAT_IDS:
        logging.warning(f"Unauthorized Telegram access attempt from chat_id={chat_id}")
        return False
    return True


async def send_message(application: Application, text: str):
    for chat_id in NOTIFY_CHAT_IDS:
        try:
            await application.bot.send_message(chat_id=chat_id, text=text)
        except Exception:
            logging.exception(f"Telegram send failed for chat_id={chat_id}")


def send_message_from_thread(
    application: Application, loop: asyncio.AbstractEventLoop, text: str
):
    asyncio.run_coroutine_threadsafe(send_message(application, text), loop)


def pi_status() -> str:
    cpu_freq = psutil.cpu_freq()
    cpu_text = f"{cpu_freq.current:.0f} MHz" if cpu_freq else "Unknown"
    cpu_pct = psutil.cpu_percent(interval=0.2)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage("/")

    temps = psutil.sensors_temperatures()
    temp = None
    for key in ("cpu_thermal", "rp1_adc"):
        if key in temps and temps[key]:
            temp = temps[key][0].current
            break

    status_msg = (
        f"💻 Raspberry Pi Status:\n"
        f"⚙️ CPU: {cpu_pct:.0f}% ({cpu_text})\n"
        f"💾 RAM: {mem.percent}%\n"
        f"💿 Disk: {disk.percent}%\n"
    )
    if temp is not None:
        status_msg += f"🌡️ Temp: {temp:.1f} C\n"

    state = "ACTIVE" if metrics["motion_active"] else "IDLE (motion gate)"
    status_msg += (
        f"\n📹 Camera: RTSP (TCP, threaded)\n"
        f"🔌 GPIO: GPIO{GPIO_PIN}\n"
        f"🚗 ALPR: {DETECTOR_BACKEND} + {OCR_MODEL}\n"
        f"⚡ Infer: {metrics['infer_ms']:.1f} ms ({metrics['active_fps']:.1f} FPS) | {state}\n"
    )
    return status_msg


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        return
    await update.message.reply_text(
        "🤖 Gate Bot is running.\n\n"
        "/open - Open the gate\n"
        "/status - Raspberry Pi status\n"
        "/reboot - Reboot Raspberry Pi"
    )


async def open_gate(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        return
    logging.info(f"Manual gate opening requested by chat_id={update.effective_chat.id}")
    await update.message.reply_text("🔓 Gate opening...")
    await asyncio.to_thread(relay_pulse, 1.0)


async def status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        return
    await update.message.reply_text(pi_status())


def _format_uptime(seconds: float) -> str:
    total = int(seconds)
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, _ = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    parts.append(f"{minutes}m")
    return " ".join(parts)


def write_reboot_reason(reason: str) -> None:
    try:
        REBOOT_REASON_FILE.write_text(reason.strip() + "\n", encoding="utf-8")
    except Exception:
        logging.exception("Failed to write reboot reason marker")


def detect_startup_reason() -> tuple[str, str]:
    """
    Distinguish a real Pi reboot (and its cause) from a service-only restart.
    Returns (headline, reason_text).
    """
    try:
        uptime_s = float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0])
    except Exception:
        uptime_s = 0.0

    # Consume any planned reboot marker written before shutdown
    marker_reason = None
    if REBOOT_REASON_FILE.is_file():
        try:
            text = REBOOT_REASON_FILE.read_text(encoding="utf-8").strip()
            if text:
                marker_reason = text
        except Exception:
            logging.exception("Failed to read reboot reason marker")
        finally:
            try:
                REBOOT_REASON_FILE.unlink(missing_ok=True)
            except Exception:
                logging.exception("Failed to remove reboot reason marker")

    if uptime_s >= REBOOT_UPTIME_THRESHOLD_SECONDS:
        return (
            "Gate Bot service restarted",
            f"🔁 Service restart only (Pi did not reboot; uptime {_format_uptime(uptime_s)})",
        )

    if marker_reason:
        return ("Raspberry Pi rebooted", marker_reason)

    # Inspect previous boot's final logs via persistent journalctl
    try:
        proc = subprocess.run(
            ["journalctl", "-b", "-1", "-n", "40", "--no-pager"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        tail = proc.stdout if proc.returncode == 0 else ""
        lower = tail.lower()

        if "kernel panic" in lower or ("watchdog" in lower and "reset" in lower):
            return ("Raspberry Pi rebooted", "💥 Kernel panic or watchdog reset")

        clean_markers = (
            "journal stopped",
            "reached target reboot",
            "reached target shutdown",
            "reached target power-off",
            "shutting down",
            "systemd-shutdown",
        )
        if any(m in lower for m in clean_markers):
            return ("Raspberry Pi rebooted", "🖥️ Manual reboot or shutdown (SSH / desktop)")

        if tail.strip():
            return ("Raspberry Pi rebooted", "⚡ Unexpected power loss / electricity shutdown")
    except Exception:
        logging.exception("Failed to inspect journalctl for reboot reason")

    # Fallback: check wtmp shutdown/crash records via `last -x`
    try:
        proc = subprocess.run(
            ["last", "-x", "-n", "4", "reboot", "shutdown"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if len(lines) >= 2:
            if lines[1].startswith("shutdown"):
                return ("Raspberry Pi rebooted", "🖥️ Manual reboot or shutdown (SSH / desktop)")
            if "crash" in lines[1].lower():
                return ("Raspberry Pi rebooted", "⚡ Unexpected power loss / electricity shutdown")
    except Exception:
        logging.exception("Failed to inspect last -x for reboot reason")

    return ("Raspberry Pi rebooted", "❓ Unknown reboot reason")


async def reboot_pi(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        return
    await update.message.reply_text("🔃 Rebooting Raspberry Pi...")
    logging.warning("Raspberry Pi reboot requested from Telegram")
    write_reboot_reason("👤 Manual reboot via Telegram")
    await asyncio.sleep(1)
    subprocess.run(["sudo", "reboot"], check=False)


# ============================================================
# ALPR WORKER LOOP
# ============================================================

def record_vote(plate_text: str, now_mono: float) -> int:
    q = plate_votes.setdefault(plate_text, deque())
    q.append(now_mono)
    cutoff = now_mono - VOTE_WINDOW
    while q and q[0] < cutoff:
        q.popleft()
    return len(q)


def camera_loop(
    pipeline: PlatePipeline,
    application: Application | None,
    loop: asyncio.AbstractEventLoop | None,
    test_seconds: float | None = None,
):
    global last_trigger_time, recently_seen_plates

    reader = RTSPReader(RTSP_URL)
    reader.start()
    motion_gate = MotionGate()

    last_frame_id = 0
    start_mono = monotonic()
    ema_ms = 0.0
    logging.info(
        f"Starting ALPR loop (backend={pipeline.backend}, "
        f"allowed_plates={len(ALLOWED_PLATES)}, votes={VOTES_REQUIRED}/{VOTE_WINDOW:.0f}s, "
        f"test_mode={test_seconds is not None})"
    )

    try:
        while True:
            if test_seconds is not None and (monotonic() - start_mono) >= test_seconds:
                break

            frame, frame_id, frame_ts = reader.get_latest(last_frame_id)
            if frame is None:
                sleep(0.01)
                continue
            last_frame_id = frame_id

            now_mono = monotonic()
            if (now_mono - frame_ts) > FRAME_STALE_SECONDS:
                continue

            if test_seconds is None:
                should_run, motion_active = motion_gate.should_infer(frame, now_mono)
                metrics["motion_active"] = motion_active
                if not should_run:
                    continue
            else:
                metrics["motion_active"] = True

            t0 = monotonic()
            alpr_results = pipeline.predict(frame)
            infer_ms = (monotonic() - t0) * 1000.0

            ema_ms = infer_ms if ema_ms == 0.0 else (0.8 * ema_ms + 0.2 * infer_ms)
            metrics["infer_ms"] = ema_ms
            metrics["active_fps"] = 1000.0 / ema_ms if ema_ms > 0 else 0.0
            metrics["frames_inferred"] += 1

            if not alpr_results:
                continue

            for plate_text, confidence, det_conf in alpr_results:
                now_wall = time()
                is_allowed = plate_text in ALLOWED_PLATES

                # For unauthorized plates, suppress spam if seen recently
                if not is_allowed:
                    last_seen = recently_seen_plates.get(plate_text)
                    if last_seen is not None and (now_wall - last_seen) < PLATE_SEEN_COOLDOWN:
                        continue
                    recently_seen_plates[plate_text] = now_wall
                    if len(recently_seen_plates) > 100:
                        recently_seen_plates = {
                            p: t for p, t in recently_seen_plates.items()
                            if (now_wall - t) < PLATE_SEEN_COOLDOWN
                        }
                    logging.info(
                        f"Detected Plate: {plate_text} "
                        f"(ocr={confidence:.2f}, det={det_conf:.2f}) - not authorized"
                    )
                    continue

                # Authorized plate -> check confidence
                if confidence <= OCR_CONFIDENCE_THRESHOLD:
                    logging.info(
                        f"Authorized plate {plate_text}, low OCR confidence "
                        f"{confidence:.2f} <= {OCR_CONFIDENCE_THRESHOLD:.2f}"
                    )
                    continue

                # Require multi-frame vote before opening
                votes = record_vote(plate_text, now_mono)
                if votes < VOTES_REQUIRED:
                    logging.info(
                        f"Authorized plate {plate_text} (ocr={confidence:.2f}) "
                        f"vote {votes}/{VOTES_REQUIRED}"
                    )
                    continue

                # Check gate trigger cooldown
                elapsed = now_wall - last_trigger_time
                if elapsed <= TRIGGER_COOLDOWN:
                    last_seen = recently_seen_plates.get(plate_text)
                    if last_seen is None or (now_wall - last_seen) >= PLATE_SEEN_COOLDOWN:
                        recently_seen_plates[plate_text] = now_wall
                        logging.info(
                            f"Authorized plate {plate_text} detected, cooldown active "
                            f"({elapsed:.0f}s/{TRIGGER_COOLDOWN}s)"
                        )
                    continue

                # All checks passed -> open gate
                plate_votes.pop(plate_text, None)
                if test_seconds is not None:
                    logging.info(
                        f"[TEST MODE] Would open gate for {plate_text} "
                        f"(ocr={confidence:.2f}, det={det_conf:.2f})"
                    )
                    last_trigger_time = now_wall
                    continue

                logging.info(
                    f"ALLOWED PLATE {plate_text} DETECTED "
                    f"(ocr={confidence:.2f}, det={det_conf:.2f}) - OPENING GATE"
                )
                relay_pulse(1.0)
                last_trigger_time = time()
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if application is not None and loop is not None:
                    send_message_from_thread(
                        application,
                        loop,
                        f"✅🚘 Gate opened\nPlate: {plate_text}\n"
                        f"Confidence: {confidence:.2f}\nTime: {timestamp}",
                    )
    except Exception:
        logging.exception("Unexpected error in ALPR loop")
    finally:
        reader.stop()


# ============================================================
# MAIN
# ============================================================

def validate_config(test_mode: bool) -> None:
    missing = []
    if not RTSP_URL:
        missing.append("RTSP_URL")
    if not test_mode:
        if not BOT_TOKEN:
            missing.append("BOT_TOKEN")
        if not AUTHORIZED_CHAT_IDS:
            missing.append("AUTHORIZED_CHAT_IDS")
    if missing:
        raise RuntimeError(
            f"Missing required configuration in .env / environment: {', '.join(missing)}"
        )


def run_self_test(seconds: float):
    validate_config(test_mode=True)
    logging.info(f"Running live RTSP self-test for {seconds:.0f}s (no GPIO, no Telegram)...")
    pipeline = PlatePipeline(DETECTOR_BACKEND)
    t0 = monotonic()
    camera_loop(pipeline, None, None, test_seconds=seconds)
    dt = monotonic() - t0
    logging.info(
        f"Self-test complete in {dt:.1f}s | "
        f"RTSP frames read: {metrics['frames_read']} ({metrics['frames_read']/dt:.1f} FPS) | "
        f"ALPR inferred: {metrics['frames_inferred']} ({metrics['frames_inferred']/dt:.1f} FPS) | "
        f"Avg infer: {metrics['infer_ms']:.1f} ms ({metrics['active_fps']:.1f} FPS cap)"
    )


def main():
    parser = argparse.ArgumentParser(description="Raspberry Pi ALPR Gate Bot")
    parser.add_argument(
        "--test",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Run live RTSP + ALPR test for N seconds without GPIO or Telegram",
    )
    args = parser.parse_args()

    if args.test is not None:
        run_self_test(args.test)
        return

    validate_config(test_mode=False)

    logging.info("=" * 60)
    logging.info("Gate Bot starting")
    logging.info("=" * 60)
    logging.info(f"Python {platform.python_version()} | {platform.platform()}")
    logging.info(
        f"Config loaded: {len(ALLOWED_PLATES)} allowed plates, "
        f"{len(AUTHORIZED_CHAT_IDS)} authorized chats, backend={DETECTOR_BACKEND}, detect_conf={DETECT_CONF}"
    )

    init_gpio()
    pipeline = PlatePipeline(DETECTOR_BACKEND)

    async def post_init(application: Application):
        logging.info("Telegram application started")
        loop = asyncio.get_running_loop()
        threading.Thread(
            target=camera_loop,
            args=(pipeline, application, loop, None),
            daemon=True,
        ).start()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        headline, reason = detect_startup_reason()
        logging.info(f"Startup classification: {headline} | {reason}")
        await send_message(
            application,
            f"ℹ️ {headline} at {timestamp}\n"
            f"Reason: {reason}\n"
            f"Detector: {DETECTOR_BACKEND} | OCR: {OCR_MODEL}",
        )

    application = (
        Application.builder()
        .token(BOT_TOKEN)
        .post_init(post_init)
        .build()
    )

    async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE):
        logging.error(
            f"Exception while handling an update: {context.error}",
            exc_info=context.error,
        )

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("open", open_gate))
    application.add_handler(CommandHandler("status", status))
    application.add_handler(CommandHandler("reboot", reboot_pi))
    application.add_error_handler(error_handler)

    try:
        logging.info("Starting Telegram polling...")
        application.run_polling(drop_pending_updates=True)
    finally:
        cleanup_gpio()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logging.info("Gate Bot stopped by user")
    finally:
        cleanup_gpio()
