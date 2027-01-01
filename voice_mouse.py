import time
import queue
import re
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import sounddevice as sd
import pyautogui
from pynput import keyboard
from faster_whisper import WhisperModel

import subprocess, json, tempfile, os
from rapidfuzz import fuzz
import mss
from PIL import Image

# -----------------------------
# Settings
# -----------------------------
PUSH_TO_TALK_KEY = keyboard.Key.alt_r  # Right Option (⌥). Change if you want.
SAMPLE_RATE = 16000
CHANNELS = 1

WHISPER_MODEL_SIZE = "base"  # "small" for better accuracy if you can afford it
EXEC_DELAY_SEC = 0.02

# movement defaults
NUDGE_PX = 40
MOVE_DURATION = 0.06
EDGE_MARGIN = 30

# scroll defaults
SCROLL_STEP = 500  # amount per "scroll down 1"

pyautogui.FAILSAFE = True

# -----------------------------
# Audio recorder (push-to-talk)
# -----------------------------
class PushToTalkRecorder:
    def __init__(self, samplerate=16000, channels=1):
        self.samplerate = samplerate
        self.channels = channels
        self._q = queue.Queue()
        self._recording = False
        self._stream = None

    def _callback(self, indata, frames, time_info, status):
        if status:
            pass
        self._q.put(indata.copy())

    def start(self):
        if self._recording:
            return
        self._recording = True
        self._q = queue.Queue()
        self._stream = sd.InputStream(
            samplerate=self.samplerate,
            channels=self.channels,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def stop_and_get_audio(self) -> np.ndarray:
        if not self._recording:
            return np.zeros((0,), dtype=np.float32)
        self._recording = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        chunks = []
        while not self._q.empty():
            chunks.append(self._q.get())

        if not chunks:
            return np.zeros((0,), dtype=np.float32)

        audio = np.concatenate(chunks, axis=0)  # (N, C)
        audio = audio[:, 0]  # mono

        peak = float(np.max(np.abs(audio)) + 1e-9)
        if peak > 1.0:
            audio = audio / peak
        return audio.astype(np.float32)


# -----------------------------
# Parsing helpers
# -----------------------------
def _clean_text(text: str) -> str:
    t = text.strip().lower()
    # keep digits, +, -, words
    t = re.sub(r"[^\w\s+\-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _parse_int(s: str) -> Optional[int]:
    try:
        return int(s)
    except Exception:
        return None


def _current_xy() -> Tuple[int, int]:
    x, y = pyautogui.position()
    return int(x), int(y)


def _clamp_xy(x: int, y: int) -> Tuple[int, int]:
    w, h = pyautogui.size()
    x = max(0, min(w - 1, x))
    y = max(0, min(h - 1, y))
    return x, y


def normalize_where(where: str) -> str:
    w = where.strip().lower()
    w = re.sub(r"\s+", " ", w)

    synonyms = {
        "middle": "center",
        "centre": "center",
        "top left": "top_left",
        "upper left": "top_left",
        "top right": "top_right",
        "upper right": "top_right",
        "bottom left": "bottom_left",
        "lower left": "bottom_left",
        "bottom right": "bottom_right",
        "lower right": "bottom_right",
        "center": "center",
        "left": "left",
        "right": "right",
        "top": "top",
        "bottom": "bottom",
    }
    return synonyms.get(w, "unknown")


def screen_point(where: str) -> Optional[Tuple[int, int]]:
    w, h = pyautogui.size()
    m = EDGE_MARGIN

    if where == "center":
        return (w // 2, h // 2)
    if where == "top_left":
        return (m, m)
    if where == "top_right":
        return (w - m, m)
    if where == "bottom_left":
        return (m, h - m)
    if where == "bottom_right":
        return (w - m, h - m)
    if where == "top":
        return (w // 2, m)
    if where == "bottom":
        return (w // 2, h - m)
    if where == "left":
        return (m, h // 2)
    if where == "right":
        return (w - m, h // 2)

    return None


# -----------------------------
# Command schema
# -----------------------------
@dataclass
class Command:
    type: str
    args: Dict[str, Any]


# -----------------------------
# Command parsing
# -----------------------------
def parse_command(text: str) -> Command:
    t = _clean_text(text)

    if not t:
        return Command("noop", {})

    if t in ["stop", "exit", "quit"]:
        return Command("stop", {})

    # -------------------------
    # "move X Y" or "click X Y" coords
    # -------------------------
    # e.g. "click 900 500"
    m = re.match(r"^(move|click|double click|right click)\s+(\d{1,5})\s+(\d{1,5})(?:\s+(\d+))?$", t)
    if m:
        action = m.group(1)
        x = int(m.group(2))
        y = int(m.group(3))
        count = int(m.group(4)) if m.group(4) else 1
        if action == "move":
            return Command("move_abs", {"x": x, "y": y})
        btn = "left"
        if action == "double click":
            btn = "double"
        elif action == "right click":
            btn = "right"
        return Command("click_abs", {"x": x, "y": y, "button": btn, "count": count})

    # -------------------------
    # Scroll
    # -------------------------
    # "scroll down", "scroll down 5", "scroll down 2000"
    if t.startswith("scroll"):
        direction = "down"
        if "up" in t:
            direction = "up"
        elif "down" in t:
            direction = "down"

        nums = re.findall(r"\d+", t)
        amount = None
        if nums:
            amount = int(nums[-1])

        return Command("scroll", {"dir": direction, "amount": amount})

    # -------------------------
    # Type
    # -------------------------
    m = re.match(r"^type\s+(.+)$", t)
    if m:
        return Command("type", {"text": m.group(1)})

    # -------------------------
    # Press keys (supports combos + repeats)
    # e.g. "press tab 10", "press command shift g"
    # -------------------------
    if t.startswith("press "):
        rest = t.replace("press ", "", 1).strip()

        # trailing number = repeat
        parts = rest.split()
        repeat = 1
        if parts and parts[-1].isdigit():
            repeat = int(parts[-1])
            parts = parts[:-1]

        keys = [p.replace("cmd", "command").replace("ctrl", "control") for p in parts]
        return Command("press", {"keys": keys, "repeat": repeat})

    # -------------------------
    # Dragging
    # - "drag left 300"
    # - "drag to top right"
    # - "drag center"
    # -------------------------
    if t.startswith("drag"):
        rest = t.replace("drag", "", 1).strip()

        # drag to named region
        if rest.startswith("to "):
            rest = rest.replace("to ", "", 1).strip()

        where = normalize_where(rest)
        if where != "unknown":
            return Command("drag_named", {"where": where})

        # drag direction with px
        m = re.match(r"^(left|right|up|down)\s*(\d+)?$", rest)
        if m:
            direction = m.group(1)
            dist = int(m.group(2)) if m.group(2) else 200
            return Command("drag_rel", {"dir": direction, "dist": dist})

        return Command("unknown", {"raw": text})

    # -------------------------
    # Nudge
    # "nudge left", "nudge down"
    # -------------------------
    if t.startswith("nudge "):
        direction = t.replace("nudge ", "", 1).strip()
        if direction in ["left", "right", "up", "down"]:
            return Command("move_rel", {"dir": direction, "dist": NUDGE_PX})
        return Command("unknown", {"raw": text})

    # -------------------------
    # Move relative
    # "move left 200"
    # "move up"
    # -------------------------
    if t.startswith("move "):
        rest = t.replace("move ", "", 1).strip()

        # move to named region
        where = normalize_where(rest)
        if where != "unknown":
            return Command("move_named", {"where": where})

        m = re.match(r"^(left|right|up|down)\s*(\d+)?$", rest)
        if m:
            direction = m.group(1)
            dist = int(m.group(2)) if m.group(2) else 200
            return Command("move_rel", {"dir": direction, "dist": dist})

        return Command("unknown", {"raw": text})

    # -------------------------
    # Clicks:
    # - "click"
    # - "click top right"
    # - "click left 40"
    # - "click 3" (repeat clicks)
    # - "double click center"
    # - "right click down 120"
    # -------------------------
    click_button = None
    if t.startswith("double click"):
        click_button = "double"
        rest = t.replace("double click", "", 1).strip()
    elif t.startswith("right click"):
        click_button = "right"
        rest = t.replace("right click", "", 1).strip()
    elif t.startswith("click"):
        click_button = "left"
        rest = t.replace("click", "", 1).strip()
    else:
        rest = ""

    if click_button is not None:
        # "click 3" => repeat clicks
        if rest.isdigit():
            return Command("click_here", {"button": click_button, "count": int(rest)})

        # click named region
        where = normalize_where(rest)
        if where != "unknown":
            return Command("click_named", {"button": click_button, "where": where, "count": 1})

        # click relative direction: "click left 40"
        m = re.match(r"^(left|right|up|down)\s*(\d+)?$", rest)
        if m:
            direction = m.group(1)
            dist = int(m.group(2)) if m.group(2) else NUDGE_PX
            return Command("click_rel", {"button": click_button, "dir": direction, "dist": dist, "count": 1})

        # bare click = click at cursor
        if rest == "":
            return Command("click_here", {"button": click_button, "count": 1})

        return Command("unknown", {"raw": text})

    # If they say just "center" / "top right", interpret as move there
    where = normalize_where(t)
    if where != "unknown":
        return Command("move_named", {"where": where})

    return Command("unknown", {"raw": text})


# -----------------------------
# Execution
# -----------------------------
def _apply_rel(x: int, y: int, direction: str, dist: int) -> Tuple[int, int]:
    if direction == "left":
        x -= dist
    elif direction == "right":
        x += dist
    elif direction == "up":
        y -= dist
    elif direction == "down":
        y += dist
    return _clamp_xy(x, y)


def execute_command(cmd: Command):
    time.sleep(EXEC_DELAY_SEC)

    ctype = cmd.type
    a = cmd.args

    if ctype == "noop":
        return

    if ctype == "move_named":
        pt = screen_point(a["where"])
        if pt is None:
            print("  ↳ unknown location")
            return
        pyautogui.moveTo(pt[0], pt[1], duration=MOVE_DURATION)
        return

    if ctype == "move_abs":
        x, y = _clamp_xy(int(a["x"]), int(a["y"]))
        pyautogui.moveTo(x, y, duration=MOVE_DURATION)
        return

    if ctype == "move_rel":
        x, y = _current_xy()
        x2, y2 = _apply_rel(x, y, a["dir"], int(a["dist"]))
        pyautogui.moveTo(x2, y2, duration=MOVE_DURATION)
        return

    if ctype == "click_here":
        button = a.get("button", "left")
        count = int(a.get("count", 1))
        for _ in range(max(1, count)):
            if button == "double":
                pyautogui.doubleClick()
            elif button == "right":
                pyautogui.rightClick()
            else:
                pyautogui.click()
        return

    if ctype == "click_named":
        pt = screen_point(a["where"])
        if pt is None:
            print("  ↳ unknown location")
            return
        pyautogui.moveTo(pt[0], pt[1], duration=MOVE_DURATION)
        button = a.get("button", "left")
        count = int(a.get("count", 1))
        for _ in range(max(1, count)):
            if button == "double":
                pyautogui.doubleClick()
            elif button == "right":
                pyautogui.rightClick()
            else:
                pyautogui.click()
        return

    if ctype == "click_rel":
        x, y = _current_xy()
        x2, y2 = _apply_rel(x, y, a["dir"], int(a["dist"]))
        pyautogui.moveTo(x2, y2, duration=MOVE_DURATION)
        button = a.get("button", "left")
        count = int(a.get("count", 1))
        for _ in range(max(1, count)):
            if button == "double":
                pyautogui.doubleClick()
            elif button == "right":
                pyautogui.rightClick()
            else:
                pyautogui.click()
        return

    if ctype == "click_abs":
        x, y = _clamp_xy(int(a["x"]), int(a["y"]))
        pyautogui.moveTo(x, y, duration=MOVE_DURATION)
        button = a.get("button", "left")
        count = int(a.get("count", 1))
        for _ in range(max(1, count)):
            if button == "double":
                pyautogui.doubleClick()
            elif button == "right":
                pyautogui.rightClick()
            else:
                pyautogui.click()
        return

    if ctype == "scroll":
        direction = a.get("dir", "down")
        amount = a.get("amount", None)

        # If amount is None => default one step.
        # If amount is small (<=20) => interpret as steps.
        # Else interpret as pixel-ish scroll amount.
        if amount is None:
            steps = 1
            scroll_amt = SCROLL_STEP
        else:
            amount = int(amount)
            if amount <= 20:
                steps = max(1, amount)
                scroll_amt = SCROLL_STEP
            else:
                steps = 1
                scroll_amt = amount

        signed = scroll_amt if direction == "up" else -scroll_amt
        for _ in range(steps):
            pyautogui.scroll(signed)
        return

    if ctype == "type":
        pyautogui.typewrite(a.get("text", ""), interval=0.01)
        return

    if ctype == "press":
        keys: List[str] = a.get("keys", [])
        repeat = int(a.get("repeat", 1))

        # Normalize key names a bit for pyautogui
        # Common macOS: command, option, control, shift
        norm_map = {
            "esc": "esc",
            "escape": "esc",
            "return": "enter",
        }
        keys = [norm_map.get(k, k) for k in keys]

        if not keys:
            return

        for _ in range(max(1, repeat)):
            if len(keys) == 1:
                pyautogui.press(keys[0])
            else:
                mods = keys[:-1]
                main = keys[-1]
                for m in mods:
                    pyautogui.keyDown(m)
                pyautogui.press(main)
                for m in reversed(mods):
                    pyautogui.keyUp(m)
        return

    if ctype == "drag_named":
        pt = screen_point(a["where"])
        if pt is None:
            print("  ↳ unknown drag target")
            return
        x, y = pt
        pyautogui.dragTo(x, y, duration=0.18, button="left")
        return

    if ctype == "drag_rel":
        x, y = _current_xy()
        x2, y2 = _apply_rel(x, y, a["dir"], int(a["dist"]))
        pyautogui.dragTo(x2, y2, duration=0.18, button="left")
        return

    if ctype == "unknown":
        print("  ↳ unknown command, ignored")
        return


# -----------------------------
# Main loop
# -----------------------------
def main():
    print("Loading Whisper model…")
    model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")

    recorder = PushToTalkRecorder(SAMPLE_RATE, CHANNELS)

    print("\n✅ Ready.")
    print(f"Hold {PUSH_TO_TALK_KEY} to talk, release to execute.")
    print(
        "Try:\n"
        "  - 'click', 'double click', 'right click'\n"
        "  - 'click top right', 'move center'\n"
        "  - 'move left 200', 'nudge down'\n"
        "  - 'click left 40'\n"
        "  - 'scroll down 5', 'scroll up 2000'\n"
        "  - 'type hello world'\n"
        "  - 'press command shift g', 'press tab 10'\n"
        "  - 'drag right 300', 'drag to bottom left'\n"
        "  - 'stop'\n"
    )

    running = True
    is_ptt_down = False

    def on_press(key):
        nonlocal is_ptt_down
        if key == PUSH_TO_TALK_KEY and not is_ptt_down:
            is_ptt_down = True
            recorder.start()
            print("🎙️  listening...")

    def on_release(key):
        nonlocal is_ptt_down, running
        if key == PUSH_TO_TALK_KEY and is_ptt_down:
            is_ptt_down = False
            audio = recorder.stop_and_get_audio()
            print("🧠 transcribing...")

            if len(audio) < SAMPLE_RATE * 0.25:
                print("  ↳ too short, ignored\n")
                return

            segments, info = model.transcribe(audio, language="en", vad_filter=True)
            text = " ".join([seg.text.strip() for seg in segments]).strip()

            if not text:
                print("  ↳ no speech detected\n")
                return

            print(f"🗣️  '{text}'")
            cmd = parse_command(text)
            print(f"➡️  {cmd.type} {cmd.args}")

            if cmd.type == "stop":
                running = False
                print("👋 stopping.")
                return

            execute_command(cmd)
            print("✅ done\n")

    with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        while running:
            time.sleep(0.05)

    listener.stop()


if __name__ == "__main__":
    main()