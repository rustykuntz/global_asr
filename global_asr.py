import argparse
import atexit
import collections
import ctypes
import glob
import json
import os
import queue
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave
from datetime import datetime, timezone

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ENV_FILE = os.path.join(_SCRIPT_DIR, ".env")
_FALSE_ENV_VALUES = {"0", "false", "no", "off"}


def _read_env_value(path, key):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == key:
                    return v.strip()
    except Exception:
        return None
    return None


def _resolve_venv_python(venv_path):
    """Returns the venv python path for Windows (Scripts/python.exe) and Unix (bin/python)."""
    venv_path = os.path.abspath(venv_path)
    if sys.platform.startswith("win"):
        return os.path.join(venv_path, "Scripts", "python.exe")
    return os.path.join(venv_path, "bin", "python")


def _script_relative_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(_SCRIPT_DIR, path)


def _linux_cuda_library_dirs(venv_path):
    if not sys.platform.startswith("linux"):
        return []
    patterns = [
        os.path.join(
            venv_path,
            "lib",
            "python*",
            "site-packages",
            "nvidia",
            package,
            "lib",
        )
        for package in ("cublas", "cudnn", "cuda_nvrtc")
    ]
    return [
        path
        for pattern in patterns
        for path in sorted(glob.glob(pattern))
        if os.path.isdir(path)
    ]


def _ensure_venv_active():
    if os.getenv("ASR_SKIP_VENV_REEXEC", "0") == "1":
        return

    configured = os.getenv("ASR_VENV_PATH") or _read_env_value(_ENV_FILE, "ASR_VENV_PATH") or ".venv"
    if not os.path.isabs(configured):
        configured = os.path.join(_SCRIPT_DIR, configured)

    venv_python = _resolve_venv_python(configured)
    if not os.path.exists(venv_python):
        print("Venv not found for global_asr.")
        print("Suggested setup:")
        print("  python -m venv .venv")
        if sys.platform.startswith("win"):
            print("  .venv\\Scripts\\activate")
        else:
            print("  source .venv/bin/activate")
        print("  python setup_asr.py")
        raise SystemExit(1)

    target_prefix = os.path.realpath(configured)
    current_prefix = os.path.realpath(getattr(sys, "prefix", ""))
    env_venv = os.getenv("VIRTUAL_ENV")
    venv_active = bool(
        (env_venv and os.path.realpath(env_venv) == target_prefix)
        or (
            current_prefix == target_prefix
            and getattr(sys, "base_prefix", sys.prefix) != sys.prefix
        )
    )

    env = os.environ.copy()
    needs_reexec = not venv_active
    cuda_dirs = _linux_cuda_library_dirs(configured)
    if cuda_dirs:
        current_dirs = [path for path in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if path]
        merged_dirs = list(dict.fromkeys([*cuda_dirs, *current_dirs]))
        merged_library_path = os.pathsep.join(merged_dirs)
        if env.get("LD_LIBRARY_PATH", "") != merged_library_path:
            env["LD_LIBRARY_PATH"] = merged_library_path
            needs_reexec = True

    if not needs_reexec:
        return

    if not venv_active:
        print(f"Using project venv interpreter: {venv_python}")
    env["ASR_SKIP_VENV_REEXEC"] = "1"
    script_path = os.path.abspath(sys.argv[0]) if sys.argv else os.path.join(_SCRIPT_DIR, "global_asr.py")
    os.execve(venv_python, [venv_python, script_path, *sys.argv[1:]], env)


_ensure_venv_active()

import numpy as np
from dotenv import load_dotenv

_BOOTSTRAP_WAYLAND = sys.platform.startswith("linux") and (
    os.getenv("XDG_SESSION_TYPE", "").lower() == "wayland"
    or bool(os.getenv("WAYLAND_DISPLAY"))
)
if not _BOOTSTRAP_WAYLAND:
    from pynput.keyboard import Controller, Key, KeyCode, Listener

try:
    import sounddevice as sd
except OSError as e:
    if sys.platform.startswith("linux") and "PortAudio library not found" in str(e):
        print("Audio system dependency missing: PortAudio library not found.")
        print("")
        print("Install the Linux system package, then run global_asr again:")
        print("  sudo apt update")
        print("  sudo apt install -y libportaudio2")
        print("")
        print("If your distribution also needs headers for rebuilding sounddevice:")
        print("  sudo apt install -y portaudio19-dev")
        raise SystemExit(1) from None
    raise

load_dotenv(_ENV_FILE)


def _env_bool(name, default=False):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in _FALSE_ENV_VALUES


GET_FOCUS_BIN = os.path.join(_SCRIPT_DIR, "get_focus")
OVERLAY_PY = os.path.join(_SCRIPT_DIR, "overlay.py")
WHISPER_TURBO_DIR = os.path.join(_SCRIPT_DIR, "whisper-turbo-mlx")
TRANSCRIPTION_REPLACEMENTS_FILE = os.getenv("ASR_REPLACEMENTS_FILE", "transcription_replacements.txt")
if not os.path.isabs(TRANSCRIPTION_REPLACEMENTS_FILE):
    TRANSCRIPTION_REPLACEMENTS_FILE = os.path.join(_SCRIPT_DIR, TRANSCRIPTION_REPLACEMENTS_FILE)
IS_MAC = sys.platform == "darwin"
IS_WINDOWS = sys.platform.startswith("win")
IS_LINUX = sys.platform.startswith("linux")
IS_WAYLAND = IS_LINUX and _BOOTSTRAP_WAYLAND
FASTER_WHISPER_MODEL = os.getenv("FASTER_WHISPER_MODEL", "large-v3-turbo")
FASTER_WHISPER_DEVICE = os.getenv(
    "FASTER_WHISPER_DEVICE",
    "cuda" if IS_LINUX else "auto",
)
FASTER_WHISPER_COMPUTE_TYPE = os.getenv(
    "FASTER_WHISPER_COMPUTE_TYPE",
    "float16" if IS_LINUX else "int8" if IS_WINDOWS else "default",
)


# Audio and ASR config
SAMPLE_RATE = 16000


def _env_int_clamped(name, default, minimum, maximum):
    try:
        value = int(float(os.getenv(name, default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, int(value)))


FASTER_WHISPER_BEAM_SIZE = _env_int_clamped("FASTER_WHISPER_BEAM_SIZE", 1, 1, 20)
FASTER_WHISPER_BEST_OF = _env_int_clamped("FASTER_WHISPER_BEST_OF", 1, 1, 20)
FASTER_WHISPER_CONDITION_ON_PREVIOUS_TEXT = _env_bool(
    "FASTER_WHISPER_CONDITION_ON_PREVIOUS_TEXT",
    True,
)
FASTER_WHISPER_WITHOUT_TIMESTAMPS = _env_bool(
    "FASTER_WHISPER_WITHOUT_TIMESTAMPS",
    True,
)
WHISPER_TURBO_WITHOUT_TIMESTAMPS = _env_bool("WHISPER_TURBO_WITHOUT_TIMESTAMPS", True)
WHISPER_TURBO_CONDITION_ON_PREVIOUS_TEXT = _env_bool("WHISPER_TURBO_CONDITION_ON_PREVIOUS_TEXT", True)
# Restricts auto language detection, e.g. "en,he"; empty allows every Whisper language.
ASR_LANGUAGES = [
    code.strip().lower()
    for code in (os.getenv("ASR_LANGUAGES", "") or "").split(",")
    if code.strip()
]
# Biases local Whisper toward the vocabulary terms and replacement targets in the replacements file.
ASR_VOCABULARY_PROMPT = _env_bool("ASR_VOCABULARY_PROMPT", False)
VAD_POSITIVE_THRESHOLD = float(os.getenv("VAD_POSITIVE_THRESHOLD", 0.3))
VAD_NEGATIVE_THRESHOLD = float(os.getenv("VAD_NEGATIVE_THRESHOLD", 0.25))
MIN_SPEECH_DURATION_MS = int(os.getenv("VAD_MIN_SPEECH_DURATION_MS", 400))
MIN_SILENCE_DURATION_MS = int(os.getenv("VAD_REDEMPTION_DURATION_MS", 1000))
SPEECH_PAD_MS = int(os.getenv("VAD_PRE_SPEECH_PADDING_MS", 800))
USER_SPEAKING_THRESHOLD = float(os.getenv("VAD_USER_SPEAKING_THRESHOLD", 0.6))
SILENCE_WAIT = (os.getenv("ASR_SILENCE_WAIT", "normal") or "normal").strip().lower()
SILENCE_WAIT_MS = {
    "normal": MIN_SILENCE_DURATION_MS,
    "long": 2500,
}

ASR_DICTATION_THRESHOLD = float(os.getenv("ASR_DICTATION_THRESHOLD", -0.12))
ASR_COMMAND_THRESHOLD = float(os.getenv("ASR_COMMAND_THRESHOLD", -0.2))
ASR_ENERGY_THRESHOLD = float(os.getenv("ASR_ENERGY_THRESHOLD", -45.6))
# Above this the text is a repetition loop ("TOOL.md, TOOL.md, ...").
ASR_MAX_COMPRESSION_RATIO = float(os.getenv("ASR_MAX_COMPRESSION_RATIO", 3.0))
TOOL_INSTRUCTION_DURATION = float(os.getenv("TOOL_INSTRUCTION_DURATION", 2.5))
ASR_SEND_WINDOW_DURATION_S = float(os.getenv("ASR_SEND_WINDOW_DURATION_S", 5.0))
MODE_OVERLAY_DURATION_S = max(3.0, min(5.0, float(os.getenv("MODE_OVERLAY_DURATION_S", 4.0))))
AUDIO_DUCKING_ENABLED = IS_MAC and _env_bool("ASR_DUCK_OUTPUT_AUDIO", True)
AUDIO_DUCK_OUTPUT_VOLUME = _env_int_clamped("ASR_DUCK_OUTPUT_VOLUME", 0, 0, 100)
AUDIO_DUCK_FADE_MS = _env_int_clamped("ASR_DUCK_FADE_MS", 180, 0, 2000)
# Keep capturing briefly after the stop key so the last word still in the input
# pipeline (Bluetooth mics add a few hundred ms of latency) is not cut off.
MANUAL_STOP_TAIL_MS = _env_int_clamped("ASR_STOP_TAIL_MS", 400, 0, 2000)

# Context filters (auto mode only)
DISAPPROVED_APPS = ["Calculator", "System Settings", "Finder"]
ALLOWED_ROLES = ["AXTextArea", "AXTextField", "AXComboBox"]
# Focused roles that are clearly not text input. In MANUAL mode the transcription goes
# to the clipboard instead of being typed as keystrokes (which would trigger shortcuts).
# AXGroup, AXWebArea and Unknown are deliberately absent: Chrome often reports real web
# text boxes that way, so those keep typing.
NON_TEXT_ROLES = {
    "AXBrowser", "AXButton", "AXCell", "AXCheckBox", "AXDisclosureTriangle", "AXGrid",
    "AXImage", "AXLink", "AXList", "AXMenu", "AXMenuBar", "AXMenuBarItem", "AXMenuButton",
    "AXMenuItem", "AXOutline", "AXPopUpButton", "AXRadioButton", "AXRow", "AXSlider",
    "AXTabGroup", "AXTable", "AXToolbar", "AXWindow",
}
CLIPBOARD_FALLBACK = _env_bool("ASR_CLIPBOARD_FALLBACK", True)
WINDOWS_ALLOWED_ROLES = ["EditControl", "DocumentControl", "ComboBoxControl"]
TRUSTED_APPS_WITHOUT_ROLE = os.getenv(
    "TRUSTED_APPS_WITHOUT_ROLE", "Code,Terminal,iTerm2,Cursor,Hyper"
).split(",")
CMD_ENTER_APPS = os.getenv("CMD_ENTER_APPS", "Code,Cursor,Google Chrome,Arc").split(",")

# Keybindings
def _parse_key(value, default):
    name = (value or default).strip().lower()
    aliases = {"return": "enter", "escape": "esc", "control": "ctrl"}
    name = aliases.get(name, name)
    if len(name) == 1 or re.fullmatch(r"f(?:[1-9]|1[0-9]|20)", name):
        return name
    if name in {
        "alt", "alt_l", "alt_r", "backspace", "caps_lock", "cmd", "cmd_l",
        "cmd_r", "ctrl", "ctrl_l", "ctrl_r", "delete", "down", "end",
        "enter", "esc", "home", "insert", "left", "page_down", "page_up",
        "right", "shift", "shift_l", "shift_r", "space", "tab", "up",
    }:
        return name
    return default


def _key_name(key):
    if isinstance(key, str):
        return _parse_key(key, key)
    char = getattr(key, "char", None)
    if char:
        return char.lower()
    name = getattr(key, "name", None)
    if name:
        return _parse_key(name, name)
    text = str(key)
    if text.startswith("Key."):
        return _parse_key(text[4:], text[4:])
    return text.lower()


ACTION_KEY = _parse_key(os.getenv("ASR_ACTION_KEY"), "f4")
MODE_KEY = _parse_key(os.getenv("ASR_MODE_KEY"), "f6")
CANCEL_KEY = _parse_key(os.getenv("ASR_CANCEL_KEY"), "esc")
STOP_KEY = _parse_key(os.getenv("ASR_STOP_KEY"), "enter")


_EVDEV_SPECIAL_KEYS = {
    "alt": "KEY_LEFTALT",
    "alt_l": "KEY_LEFTALT",
    "alt_r": "KEY_RIGHTALT",
    "backspace": "KEY_BACKSPACE",
    "caps_lock": "KEY_CAPSLOCK",
    "cmd": "KEY_LEFTMETA",
    "cmd_l": "KEY_LEFTMETA",
    "cmd_r": "KEY_RIGHTMETA",
    "ctrl": "KEY_LEFTCTRL",
    "ctrl_l": "KEY_LEFTCTRL",
    "ctrl_r": "KEY_RIGHTCTRL",
    "delete": "KEY_DELETE",
    "down": "KEY_DOWN",
    "end": "KEY_END",
    "enter": "KEY_ENTER",
    "esc": "KEY_ESC",
    "home": "KEY_HOME",
    "insert": "KEY_INSERT",
    "left": "KEY_LEFT",
    "page_down": "KEY_PAGEDOWN",
    "page_up": "KEY_PAGEUP",
    "right": "KEY_RIGHT",
    "shift": "KEY_LEFTSHIFT",
    "shift_l": "KEY_LEFTSHIFT",
    "shift_r": "KEY_RIGHTSHIFT",
    "space": "KEY_SPACE",
    "tab": "KEY_TAB",
    "up": "KEY_UP",
    "/": "KEY_SLASH",
    ".": "KEY_DOT",
    ",": "KEY_COMMA",
    ";": "KEY_SEMICOLON",
    "'": "KEY_APOSTROPHE",
    "[": "KEY_LEFTBRACE",
    "]": "KEY_RIGHTBRACE",
    "\\": "KEY_BACKSLASH",
    "`": "KEY_GRAVE",
    "-": "KEY_MINUS",
    "=": "KEY_EQUAL",
}


def _evdev_code_name(key_name):
    key_name = _parse_key(key_name, key_name)
    if re.fullmatch(r"f(?:[1-9]|1[0-9]|20)", key_name):
        return f"KEY_{key_name.upper()}"
    if len(key_name) == 1 and key_name.isalpha():
        return f"KEY_{key_name.upper()}"
    if len(key_name) == 1 and key_name.isdigit():
        return f"KEY_{key_name}"
    return _EVDEV_SPECIAL_KEYS.get(key_name)


class PynputKeyboardAdapter:
    def __init__(self):
        self._controller = Controller()

    @staticmethod
    def _key(key_name):
        key = getattr(Key, key_name, None)
        return key if key is not None else KeyCode.from_char(key_name)

    def tap(self, key_name):
        key = self._key(key_name)
        self._controller.press(key)
        self._controller.release(key)

    def hotkey(self, *key_names):
        keys = [self._key(name) for name in key_names]
        for key in keys:
            self._controller.press(key)
        for key in reversed(keys):
            self._controller.release(key)

    def type_text(self, text):
        self._controller.type(text)


class WaylandKeyboardAdapter:
    DEVICE_NAME = "Global ASR Virtual Keyboard"

    def __init__(self):
        import evdev

        self._evdev = evdev
        key_names = {"ctrl", "shift", "insert", "enter"}
        key_codes = [self._code(name) for name in key_names]
        try:
            self._device = evdev.UInput(
                {evdev.ecodes.EV_KEY: key_codes},
                name=self.DEVICE_NAME,
            )
        except OSError as e:
            raise RuntimeError(
                "Cannot create the Wayland virtual keyboard via /dev/uinput. "
                "Run setup_asr.py, then sign out and back in."
            ) from e

    def _code(self, key_name):
        code_name = _evdev_code_name(key_name)
        if not code_name:
            raise ValueError(f"Unsupported Wayland key: {key_name}")
        return getattr(self._evdev.ecodes, code_name)

    def _write(self, key_name, pressed):
        self._device.write(
            self._evdev.ecodes.EV_KEY,
            self._code(key_name),
            1 if pressed else 0,
        )
        self._device.syn()

    def tap(self, key_name):
        self._write(key_name, True)
        self._write(key_name, False)

    def hotkey(self, *key_names, hold_s=0.02):
        for key_name in key_names:
            self._write(key_name, True)
        time.sleep(hold_s)
        for key_name in reversed(key_names):
            self._write(key_name, False)

    def type_text(self, text):
        raise RuntimeError("Wayland text insertion uses the clipboard path")


class WaylandKeyboardListener:
    def __init__(self, on_press_callback, key_names):
        import evdev

        self._evdev = evdev
        self._callback = on_press_callback
        self._stop_event = threading.Event()
        self._thread = None
        self._code_to_name = {}
        for key_name in key_names:
            code_name = _evdev_code_name(key_name)
            if not code_name or not hasattr(evdev.ecodes, code_name):
                raise RuntimeError(f"Unsupported Wayland hotkey: {key_name}")
            self._code_to_name[getattr(evdev.ecodes, code_name)] = key_name
        self._devices = self._open_keyboards()

    def _open_keyboards(self):
        devices = []
        denied = []
        for path in self._evdev.list_devices():
            try:
                device = self._evdev.InputDevice(path)
            except PermissionError:
                denied.append(path)
                continue
            except OSError:
                continue
            capabilities = device.capabilities().get(self._evdev.ecodes.EV_KEY, [])
            if device.name != WaylandKeyboardAdapter.DEVICE_NAME and any(
                code in capabilities for code in self._code_to_name
            ):
                devices.append(device)
            else:
                device.close()
        if devices:
            return devices
        detail = f" Unreadable devices: {', '.join(denied)}." if denied else ""
        raise RuntimeError(
            "No readable Wayland keyboard device was found. Run setup_asr.py, "
            f"then sign out and back in.{detail}"
        )

    def start(self):
        self._thread = threading.Thread(target=self._run, name="wayland-hotkeys", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        for device in self._devices:
            try:
                device.close()
            except OSError:
                pass

    def _run(self):
        while not self._stop_event.is_set():
            try:
                readable, _, _ = select.select(self._devices, [], [], 1.0)
            except (OSError, ValueError):
                break
            for device in readable:
                try:
                    events = device.read()
                except OSError:
                    continue
                for event in events:
                    if event.type != self._evdev.ecodes.EV_KEY or event.value != 1:
                        continue
                    key_name = self._code_to_name.get(event.code)
                    if key_name:
                        self._callback(key_name)

# Runtime state
keyboard_controller = None
processing_lock = threading.Lock()

MODE = "manual"  # manual | auto | off
AUTO_ASR_ENABLED = True

SESSION_COUNTER = 0
last_paste_time = 0.0

SELECTED_LANGUAGE = "auto"
STT_BACKEND = "local"  # local | openai
OPENAI_MODEL = "whisper-1"
OPENAI_PROMPT = ""

# Optional engine in auto mode
context_engine = None

# Audio runtime objects
vad_audio = None
manual_recording_overlay_proc = None
_audio_duck_restore_volume = None
_audio_duck_lock = threading.Lock()
_audio_toolbox = None


class _AudioObjectPropertyAddress(ctypes.Structure):
    _fields_ = [
        ("mSelector", ctypes.c_uint32),
        ("mScope", ctypes.c_uint32),
        ("mElement", ctypes.c_uint32),
    ]

# Lazy-loaded backend/runtime dependencies
_vad_model = None
_local_transcribe = None
_local_load_model = None
_local_backend_kind = None
_local_backend_obj = None
_openai_client = None
_win_uia = None
_win_uia_import_error_logged = False
_transcription_replacements = []
_transcription_replacements_mtime = None
_transcription_vocabulary = []

# JSON logs
_log_file = None
_drop_log_file = None
_log_path = os.path.join(_SCRIPT_DIR, "asr_log.jsonl")
_drop_log_path = os.path.join(_SCRIPT_DIR, "auto-mode-log.jsonl")


def _open_log():
    global _log_file, _drop_log_file
    try:
        _log_file = open(_log_path, "a", encoding="utf-8")
    except Exception:
        pass
    try:
        _drop_log_file = open(_drop_log_path, "a", encoding="utf-8")
    except Exception:
        pass


def _close_log():
    global _log_file, _drop_log_file
    for f in (_log_file, _drop_log_file):
        if f:
            try:
                f.close()
            except Exception:
                pass
    _log_file = None
    _drop_log_file = None


def _write_jsonl(f, entry):
    if f is None:
        return
    try:
        f.write(json.dumps(entry) + "\n")
        f.flush()
    except Exception:
        pass


def log_event(event, **data):
    entry = {"ts": datetime.now(timezone.utc).isoformat(), "event": event}
    entry.update(data)
    _write_jsonl(_log_file, entry)


def log_drop(reason, **data):
    entry = {"ts": datetime.now(timezone.utc).isoformat(), "reason": reason}
    entry.update(data)
    _write_jsonl(_drop_log_file, entry)


def show_overlay_text(text, color="green", duration=None, kind=None, detail=None):
    if not (IS_MAC or IS_WINDOWS or IS_LINUX) or not os.path.exists(OVERLAY_PY):
        return None
    try:
        cmd = [
            sys.executable,
            OVERLAY_PY,
            "--text",
            text,
            "--color",
            color,
            "--parent-pid",
            str(os.getpid()),
        ]
        if duration is not None:
            cmd.extend(["--duration", str(duration)])
        if kind:
            cmd.extend(["--kind", kind])
        if detail:
            cmd.extend(["--detail", str(detail)])
        return subprocess.Popen(cmd)
    except Exception:
        return None


def show_overlay_success():
    if not (IS_MAC or IS_WINDOWS or IS_LINUX) or not os.path.exists(OVERLAY_PY):
        return
    try:
        subprocess.Popen([sys.executable, OVERLAY_PY, "--success"])
    except Exception:
        pass


def show_mode_overlay(text, color):
    show_overlay_text(text, color, duration=MODE_OVERLAY_DURATION_S)


def macos_secure_input_holder():
    """Return (pid, app name) of the process holding macOS Secure Input, or None.

    While any app holds Secure Input, macOS hides keystrokes from keyboard
    listeners, so the hotkeys stop working until that app releases it.
    """
    if not IS_MAC:
        return None
    try:
        import Quartz

        session = Quartz.CGSessionCopyCurrentDictionary() or {}
        pid = session.get("kCGSSessionSecureInputPID")
    except Exception:
        return None
    if not pid:
        return None
    try:
        command = subprocess.run(
            ["ps", "-p", str(pid), "-o", "comm="], capture_output=True, text=True, timeout=2
        ).stdout.strip()
    except Exception:
        command = ""
    match = re.search(r"([^/]+)\.app/", command)
    name = match.group(1) if match else os.path.basename(command) or "unknown app"
    return int(pid), name


def warn_if_secure_input_active():
    holder = macos_secure_input_holder()
    if holder is None:
        return
    pid, name = holder
    print("")
    print(f"WARNING: macOS Secure Input is on (macOS reports {name}, pid {pid}).")
    print("macOS hides keystrokes from Global ASR while it is on, so hotkeys will not respond.")
    print("A focused password field holds it briefly. If hotkeys stay dead, quit that app")
    print("or lock and unlock the screen; if it is loginwindow, log out and back in.")
    print("")
    log_event("secure_input_active", pid=pid, app=name)


def cleanup_stale_recording_overlays():
    # Best-effort cleanup for stale REC overlays from prior runs.
    if not (IS_MAC or IS_LINUX):
        return
    try:
        subprocess.run(
            ["pkill", "-f", f"{OVERLAY_PY} --kind rec"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        # Backward-compat with older versions that did not use --kind.
        subprocess.run(
            ["pkill", "-f", f"{OVERLAY_PY} --text REC"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except Exception:
        pass


def start_manual_recording_overlay(device_name=None):
    global manual_recording_overlay_proc
    stop_manual_recording_overlay()
    # Duration <= 0 means "no auto-timeout"; this stays visible until explicitly stopped.
    manual_recording_overlay_proc = show_overlay_text(
        "REC",
        "red",
        duration=0,
        kind="rec",
        detail=device_name or "Microphone",
    )


def stop_manual_recording_overlay():
    global manual_recording_overlay_proc
    if manual_recording_overlay_proc is None:
        return
    if manual_recording_overlay_proc.poll() is None:
        manual_recording_overlay_proc.terminate()
        try:
            manual_recording_overlay_proc.wait(timeout=0.2)
        except Exception:
            manual_recording_overlay_proc.kill()
    manual_recording_overlay_proc = None


def _coreaudio_fourcc(value):
    return struct.unpack(">I", value.encode("ascii"))[0]


_COREAUDIO_SYSTEM_OBJECT = 1
_COREAUDIO_MAIN_ELEMENT = 0
_COREAUDIO_SCOPE_GLOBAL = _coreaudio_fourcc("glob")
_COREAUDIO_SCOPE_OUTPUT = _coreaudio_fourcc("outp")
_COREAUDIO_DEFAULT_INPUT_DEVICE = _coreaudio_fourcc("dIn ")
_COREAUDIO_DEFAULT_OUTPUT_DEVICE = _coreaudio_fourcc("dOut")
_COREAUDIO_DEFAULT_SYSTEM_OUTPUT_DEVICE = _coreaudio_fourcc("sOut")
_COREAUDIO_VIRTUAL_MAIN_VOLUME = _coreaudio_fourcc("vmvc")
_COREAUDIO_VOLUME_SCALAR = _coreaudio_fourcc("volm")


def _load_audio_toolbox():
    global _audio_toolbox
    if _audio_toolbox is not None:
        return _audio_toolbox

    try:
        lib = ctypes.CDLL("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox")
        lib.AudioObjectGetPropertyData.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(_AudioObjectPropertyAddress),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        lib.AudioObjectGetPropertyData.restype = ctypes.c_int32
        lib.AudioHardwareServiceGetPropertyData.argtypes = lib.AudioObjectGetPropertyData.argtypes
        lib.AudioHardwareServiceGetPropertyData.restype = ctypes.c_int32
        set_property_argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(_AudioObjectPropertyAddress),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        lib.AudioObjectSetPropertyData.argtypes = set_property_argtypes
        lib.AudioObjectSetPropertyData.restype = ctypes.c_int32
        lib.AudioHardwareServiceSetPropertyData.argtypes = set_property_argtypes
        lib.AudioHardwareServiceSetPropertyData.restype = ctypes.c_int32
        _audio_toolbox = lib
        return _audio_toolbox
    except Exception as e:
        log_event("audio_duck_error", action="load_audiotoolbox", error=str(e))
        return None


def _macos_default_output_device():
    lib = _load_audio_toolbox()
    if lib is None:
        return None

    last_status = None
    for selector in (_COREAUDIO_DEFAULT_OUTPUT_DEVICE, _COREAUDIO_DEFAULT_SYSTEM_OUTPUT_DEVICE):
        device_id = ctypes.c_uint32(0)
        size = ctypes.c_uint32(ctypes.sizeof(device_id))
        address = _AudioObjectPropertyAddress(
            selector,
            _COREAUDIO_SCOPE_GLOBAL,
            _COREAUDIO_MAIN_ELEMENT,
        )
        status = lib.AudioObjectGetPropertyData(
            _COREAUDIO_SYSTEM_OBJECT,
            ctypes.byref(address),
            0,
            None,
            ctypes.byref(size),
            ctypes.byref(device_id),
        )
        last_status = status
        if status == 0 and device_id.value != 0:
            return device_id.value

    log_event(
        "audio_duck_error",
        action="default_output_device",
        status=last_status,
    )
    return None


def _macos_default_input_device():
    lib = _load_audio_toolbox()
    if lib is None:
        return None

    device_id = ctypes.c_uint32(0)
    size = ctypes.c_uint32(ctypes.sizeof(device_id))
    address = _AudioObjectPropertyAddress(
        _COREAUDIO_DEFAULT_INPUT_DEVICE,
        _COREAUDIO_SCOPE_GLOBAL,
        _COREAUDIO_MAIN_ELEMENT,
    )
    status = lib.AudioObjectGetPropertyData(
        _COREAUDIO_SYSTEM_OBJECT,
        ctypes.byref(address),
        0,
        None,
        ctypes.byref(size),
        ctypes.byref(device_id),
    )
    if status == 0 and device_id.value != 0:
        return device_id.value
    return None


def _refresh_sounddevice_devices():
    try:
        sd._terminate()
        sd._initialize()
        return True
    except Exception as e:
        print(f"Could not refresh audio device list: {e}")
        log_event("device_refresh_error", error=str(e))
        return False


def _macos_get_float_property(lib, device_id, address):
    for getter in (lib.AudioObjectGetPropertyData, lib.AudioHardwareServiceGetPropertyData):
        volume = ctypes.c_float(0.0)
        size = ctypes.c_uint32(ctypes.sizeof(volume))
        status = getter(
            device_id,
            ctypes.byref(address),
            0,
            None,
            ctypes.byref(size),
            ctypes.byref(volume),
        )
        if status == 0:
            return max(0.0, min(1.0, float(volume.value)))
    return None


def _macos_set_float_property(lib, device_id, address, volume):
    size = ctypes.c_uint32(ctypes.sizeof(volume))
    for setter in (lib.AudioObjectSetPropertyData, lib.AudioHardwareServiceSetPropertyData):
        status = setter(
            device_id,
            ctypes.byref(address),
            0,
            None,
            size,
            ctypes.byref(volume),
        )
        if status == 0:
            return True
    return False


def _macos_get_output_volume_scalar():
    lib = _load_audio_toolbox()
    device_id = _macos_default_output_device()
    if lib is None or device_id is None:
        return None

    for selector, element in (
        (_COREAUDIO_VIRTUAL_MAIN_VOLUME, _COREAUDIO_MAIN_ELEMENT),
        (_COREAUDIO_VOLUME_SCALAR, _COREAUDIO_MAIN_ELEMENT),
        (_COREAUDIO_VOLUME_SCALAR, 1),
        (_COREAUDIO_VOLUME_SCALAR, 2),
    ):
        address = _AudioObjectPropertyAddress(selector, _COREAUDIO_SCOPE_OUTPUT, element)
        volume = _macos_get_float_property(lib, device_id, address)
        if volume is not None:
            return volume

    log_event("audio_duck_error", action="get_volume", device_id=device_id)
    return None


def _get_macos_output_volume():
    volume = _macos_get_output_volume_scalar()
    if volume is None:
        return None
    return int(round(volume * 100))


def _macos_set_output_volume_scalar(volume):
    lib = _load_audio_toolbox()
    device_id = _macos_default_output_device()
    if lib is None or device_id is None:
        return False

    volume = ctypes.c_float(max(0.0, min(1.0, float(volume))))
    targets = (
        (_COREAUDIO_VIRTUAL_MAIN_VOLUME, _COREAUDIO_MAIN_ELEMENT),
        (_COREAUDIO_VOLUME_SCALAR, _COREAUDIO_MAIN_ELEMENT),
    )
    for selector, element in targets:
        address = _AudioObjectPropertyAddress(selector, _COREAUDIO_SCOPE_OUTPUT, element)
        if _macos_set_float_property(lib, device_id, address, volume):
            return True

    set_any_channel = False
    for element in (1, 2):
        address = _AudioObjectPropertyAddress(_COREAUDIO_VOLUME_SCALAR, _COREAUDIO_SCOPE_OUTPUT, element)
        set_channel = _macos_set_float_property(lib, device_id, address, volume)
        set_any_channel = set_any_channel or set_channel
    return set_any_channel


def _set_macos_output_volume(volume):
    ok = _macos_set_output_volume_scalar(float(volume) / 100.0)
    if not ok:
        log_event("audio_duck_error", action="set_volume", volume=volume)
    return ok


def _fade_macos_output_volume(start_volume, end_volume, duration_ms):
    start_volume = max(0.0, min(100.0, float(start_volume)))
    end_volume = max(0.0, min(100.0, float(end_volume)))
    duration_ms = max(0, int(duration_ms))

    if duration_ms == 0 or abs(start_volume - end_volume) < 0.5:
        return _set_macos_output_volume(end_volume)

    steps = max(2, min(30, duration_ms // 15))
    sleep_s = duration_ms / 1000.0 / steps
    for step in range(1, steps + 1):
        progress = step / steps
        eased = progress * progress * (3 - 2 * progress)
        volume = start_volume + ((end_volume - start_volume) * eased)
        if not _macos_set_output_volume_scalar(volume / 100.0):
            log_event("audio_duck_error", action="fade_volume", volume=round(volume, 1))
            return False
        if step < steps:
            time.sleep(sleep_s)
    return True


def duck_output_audio():
    global _audio_duck_restore_volume
    if not (IS_MAC and AUDIO_DUCKING_ENABLED):
        return

    with _audio_duck_lock:
        if _audio_duck_restore_volume is not None:
            return

        current_volume = _get_macos_output_volume()
        if current_volume is None:
            return

        target_volume = min(current_volume, AUDIO_DUCK_OUTPUT_VOLUME)
        if not _fade_macos_output_volume(current_volume, target_volume, AUDIO_DUCK_FADE_MS):
            return

        _audio_duck_restore_volume = current_volume
        log_event(
            "audio_ducked",
            original_volume=current_volume,
            duck_volume=target_volume,
            fade_ms=AUDIO_DUCK_FADE_MS,
        )


def restore_output_audio():
    global _audio_duck_restore_volume
    if not IS_MAC:
        return

    with _audio_duck_lock:
        restore_volume = _audio_duck_restore_volume
        if restore_volume is None:
            return

        current_volume = _get_macos_output_volume()
        if current_volume is None:
            current_volume = AUDIO_DUCK_OUTPUT_VOLUME

        if _fade_macos_output_volume(current_volume, restore_volume, AUDIO_DUCK_FADE_MS):
            _audio_duck_restore_volume = None
            log_event("audio_restored", volume=restore_volume, fade_ms=AUDIO_DUCK_FADE_MS)


def ensure_vad_model():
    global _vad_model
    if _vad_model is not None:
        return True

    try:
        import onnxruntime as ort
    except ImportError:
        print("Error: onnxruntime is required for AUTO mode VAD. Install: pip install onnxruntime")
        return False

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("Error: huggingface-hub is required for AUTO mode VAD model download.")
        return False

    class SileroOnnxVAD:
        def __init__(self, model_path, sample_rate=16000):
            self.sample_rate = sample_rate
            self.num_samples = 512 if sample_rate == 16000 else 256
            self.context_size = 64 if sample_rate == 16000 else 32

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1

            providers = (
                ["CPUExecutionProvider"]
                if "CPUExecutionProvider" in ort.get_available_providers()
                else None
            )
            if providers:
                self.session = ort.InferenceSession(model_path, providers=providers, sess_options=opts)
            else:
                self.session = ort.InferenceSession(model_path, sess_options=opts)

            self.reset_states()

        def reset_states(self, batch_size=1):
            self._state = np.zeros((2, batch_size, 128), dtype=np.float32)
            self._context = np.zeros((batch_size, 0), dtype=np.float32)
            self._last_batch_size = 0

        def process(self, x):
            x = np.asarray(x, dtype=np.float32)
            if x.ndim == 1:
                x = x.reshape(1, -1)
            if x.ndim != 2:
                raise ValueError(f"Unexpected audio shape: {x.shape}")

            if x.shape[1] < self.num_samples:
                x = np.pad(x, ((0, 0), (0, self.num_samples - x.shape[1])), mode="constant")
            elif x.shape[1] > self.num_samples:
                x = x[:, : self.num_samples]

            batch_size = x.shape[0]
            if not self._last_batch_size or self._last_batch_size != batch_size:
                self.reset_states(batch_size)

            if self._context.shape[1] == 0:
                self._context = np.zeros((batch_size, self.context_size), dtype=np.float32)

            x_cat = np.concatenate([self._context, x], axis=1)
            ort_inputs = {
                "input": x_cat.astype(np.float32),
                "state": self._state.astype(np.float32),
                "sr": np.array(self.sample_rate, dtype=np.int64),
            }
            ort_outs = self.session.run(None, ort_inputs)
            out, state = ort_outs

            self._state = state
            self._context = x_cat[:, -self.context_size :]
            self._last_batch_size = batch_size

            out = np.asarray(out).reshape(-1)
            return float(out[0]) if out.size else 0.0

    model_repo = os.getenv("SILERO_VAD_ONNX_REPO", "deepghs/silero-vad-onnx")
    model_file = os.getenv("SILERO_VAD_ONNX_FILE", "silero_vad.onnx")
    cache_dir = os.path.join(_SCRIPT_DIR, ".cache")

    try:
        print("Loading Silero VAD (ONNX)...")
        model_path = hf_hub_download(repo_id=model_repo, filename=model_file, cache_dir=cache_dir)
        _vad_model = SileroOnnxVAD(model_path=model_path, sample_rate=SAMPLE_RATE)
        print("Silero VAD (ONNX) loaded.")
        return True
    except Exception as e:
        print(f"Error loading Silero VAD ONNX model: {e}")
        return False


def _nvidia_gpu_names():
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip().startswith("GPU ")]


def ensure_local_backend():
    global _local_transcribe, _local_load_model, _local_backend_kind, _local_backend_obj
    if _local_transcribe is not None and _local_load_model is not None and _local_backend_kind is not None:
        return True

    if IS_MAC:
        if not os.path.isdir(WHISPER_TURBO_DIR):
            print(f"Error: local backend not found: {WHISPER_TURBO_DIR}")
            return False

        if WHISPER_TURBO_DIR not in sys.path:
            sys.path.append(WHISPER_TURBO_DIR)

        try:
            from whisper_turbo import load_model as local_load_model, transcribe as local_transcribe
        except ImportError as e:
            print(f"Error importing local backend whisper_turbo: {e}")
            return False

        _local_transcribe = local_transcribe
        _local_load_model = local_load_model
        _local_backend_kind = "mlx"
        return True

    if not (IS_WINDOWS or IS_LINUX):
        print("Error: local backend is supported on macOS (MLX) and Windows/Linux (faster-whisper).")
        return False

    try:
        import ctranslate2
        import faster_whisper
        from faster_whisper import WhisperModel
    except ImportError as e:
        print(
            "Error: faster-whisper/CTranslate2 is required for the local backend. "
            "Run python setup_asr.py."
        )
        print(f"Import error: {e}")
        return False

    if IS_LINUX and FASTER_WHISPER_DEVICE == "auto":
        print("Error: FASTER_WHISPER_DEVICE=auto is disabled on Linux to prevent silent CPU fallback.")
        print("Use FASTER_WHISPER_DEVICE=cuda or FASTER_WHISPER_DEVICE=cpu.")
        return False

    if IS_LINUX and FASTER_WHISPER_DEVICE == "cuda":
        gpus = _nvidia_gpu_names()
        if not gpus:
            print("Error: FASTER_WHISPER_DEVICE=cuda, but nvidia-smi -L reported no GPU.")
            return False
        try:
            cuda_device_count = ctranslate2.get_cuda_device_count()
        except Exception as e:
            print(f"Error initializing the CTranslate2 CUDA runtime: {e}")
            print("Run python setup_asr.py to reinstall the Linux CUDA runtime packages.")
            return False
        if cuda_device_count < 1:
            print("Error: CTranslate2 reported zero CUDA devices; CPU fallback is disabled.")
            return False
        print(f"CTranslate2 CUDA devices: {cuda_device_count}")

    print(
        f"Using faster-whisper {faster_whisper.__version__} / "
        f"CTranslate2 {ctranslate2.__version__}"
    )

    def local_load_model():
        global _local_backend_obj
        if _local_backend_obj is None:
            print(
                "Loading local faster-whisper model "
                f"({FASTER_WHISPER_MODEL}, device={FASTER_WHISPER_DEVICE}, compute={FASTER_WHISPER_COMPUTE_TYPE})..."
            )
            _local_backend_obj = WhisperModel(
                FASTER_WHISPER_MODEL,
                device=FASTER_WHISPER_DEVICE,
                compute_type=FASTER_WHISPER_COMPUTE_TYPE,
            )
        return _local_backend_obj

    def pick_language(model, audio, allowed_languages):
        try:
            _, _, language_probs = model.detect_language(audio)
        except Exception as e:
            print(f"Language detection failed: {e}")
            return None
        allowed = [(code, prob) for code, prob in language_probs if code in allowed_languages]
        return max(allowed, key=lambda item: item[1])[0] if allowed else None

    def local_transcribe(audio, lang, initial_prompt=None, allowed_languages=None):
        model = local_load_model()
        kwargs = {
            "task": "transcribe",
            "word_timestamps": False,
            "without_timestamps": FASTER_WHISPER_WITHOUT_TIMESTAMPS,
            "beam_size": FASTER_WHISPER_BEAM_SIZE,
            "best_of": FASTER_WHISPER_BEST_OF,
            "temperature": 0.0,
            "condition_on_previous_text": FASTER_WHISPER_CONDITION_ON_PREVIOUS_TEXT,
        }
        if lang and lang != "auto":
            kwargs["language"] = lang
        elif allowed_languages:
            language = pick_language(model, audio, allowed_languages)
            if language:
                kwargs["language"] = language
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        clips = quiet_split_clip_timestamps(audio)
        if clips:
            kwargs["clip_timestamps"] = clips

        segments_iter, info = model.transcribe(audio, **kwargs)
        segments = list(segments_iter)
        if initial_prompt and any((getattr(seg, "compression_ratio", 0) or 0) > ASR_MAX_COMPRESSION_RATIO for seg in segments):
            # The glossary prompt can push decoding into repetition loops; retry without it and
            # let faster-whisper fall back to sampling if it still repeats.
            kwargs.pop("initial_prompt", None)
            kwargs["temperature"] = [0.0, 0.4]
            segments_iter, info = model.transcribe(audio, **kwargs)
            segments = list(segments_iter)
        text = "".join(getattr(seg, "text", "") for seg in segments).strip()

        logprobs = [getattr(seg, "avg_logprob", None) for seg in segments]
        logprobs = [lp for lp in logprobs if isinstance(lp, (int, float))]
        avg_logprob = (sum(logprobs) / len(logprobs)) if logprobs else None

        no_speech_values = [getattr(seg, "no_speech_prob", None) for seg in segments]
        no_speech_values = [value for value in no_speech_values if isinstance(value, (int, float))]
        no_speech_prob = max(no_speech_values) if no_speech_values else None

        compression_values = [getattr(seg, "compression_ratio", None) for seg in segments]
        compression_values = [value for value in compression_values if isinstance(value, (int, float))]
        compression_ratio = max(compression_values) if compression_values else None

        detected_lang = getattr(info, "language", "unknown") or "unknown"
        return {
            "text": text,
            "avg_logprob": avg_logprob,
            "language": detected_lang,
            "no_speech_prob": no_speech_prob,
            "compression_ratio": compression_ratio,
        }

    if IS_LINUX:
        try:
            local_load_model()
        except Exception as e:
            print(f"Error loading faster-whisper on {FASTER_WHISPER_DEVICE}: {e}")
            print("Run python setup_asr.py to repair the local backend.")
            return False

    _local_transcribe = local_transcribe
    _local_load_model = local_load_model
    _local_backend_kind = "faster_whisper"
    return True


def quiet_split_clip_timestamps(audio, max_s=30.0, min_s=20.0, min_tail_s=2.0):
    # faster-whisper cuts audio into fixed 30s windows when timestamps are disabled;
    # split long audio at the quietest point late in each window instead.
    frame = SAMPLE_RATE // 100
    n_frames = len(audio) // frame
    max_frames, min_frames, min_tail = int(max_s * 100), int(min_s * 100), int(min_tail_s * 100)
    if n_frames <= max_frames:
        return None
    frames = np.asarray(audio[: n_frames * frame], dtype=np.float64).reshape(n_frames, frame)
    loudness = np.convolve(np.sqrt(np.mean(frames ** 2, axis=1)), np.ones(20) / 20, mode="same")
    clips, start = [], 0
    while n_frames - start > max_frames:
        lo = start + min_frames
        hi = min(start + max_frames, n_frames - min_tail)
        end = lo + int(np.argmin(loudness[lo:hi])) if hi > lo else start + max_frames
        clips.extend([start / 100, end / 100])
        start = end
    clips.extend([start / 100, len(audio) / SAMPLE_RATE])
    return clips


def ensure_openai_backend():
    global _openai_client
    if _openai_client is not None:
        return True

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("Error: OPENAI_API_KEY is required for --stt-backend openai")
        return False

    try:
        from openai import OpenAI
    except ImportError:
        print("Error: openai package is required for --stt-backend openai. Install: pip install openai")
        return False

    _openai_client = OpenAI(api_key=api_key)
    return True


def transcribe_audio_local(audio_data):
    if not ensure_local_backend():
        return None

    _local_load_model()
    initial_prompt = vocabulary_prompt()
    if _local_backend_kind == "faster_whisper":
        result = _local_transcribe(
            audio=np.ascontiguousarray(audio_data, dtype=np.float32).reshape(-1),
            lang=SELECTED_LANGUAGE,
            initial_prompt=initial_prompt,
            allowed_languages=ASR_LANGUAGES,
        )
    else:
        result = _local_transcribe(
            path_audio=audio_data,
            lang=SELECTED_LANGUAGE,
            without_timestamps=WHISPER_TURBO_WITHOUT_TIMESTAMPS,
            initial_prompt=initial_prompt,
            allowed_languages=ASR_LANGUAGES,
            condition_on_previous_text=WHISPER_TURBO_CONDITION_ON_PREVIOUS_TEXT,
        )

    text = str(result.get("text", "")).strip()
    avg_logprob = result.get("avg_logprob")
    detected_lang = result.get("language", "unknown")
    return {
        "text": text,
        "avg_logprob": avg_logprob,
        "language": detected_lang,
        "no_speech_prob": result.get("no_speech_prob"),
        "compression_ratio": result.get("compression_ratio"),
    }


def write_temp_wav(audio_data):
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)

    pcm = np.clip(audio_data, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())

    return path


def transcribe_audio_openai(audio_data):
    if not ensure_openai_backend():
        return None

    tmp_path = write_temp_wav(audio_data)
    try:
        with open(tmp_path, "rb") as audio_file:
            kwargs = {
                "model": OPENAI_MODEL,
                "file": audio_file,
                "response_format": "verbose_json",
            }
            if SELECTED_LANGUAGE and SELECTED_LANGUAGE != "auto":
                kwargs["language"] = SELECTED_LANGUAGE
            if OPENAI_PROMPT:
                kwargs["prompt"] = OPENAI_PROMPT

            response = _openai_client.audio.transcriptions.create(**kwargs)

        text = ""
        language = "unknown"

        if isinstance(response, str):
            text = response.strip()
        else:
            text = getattr(response, "text", "")
            language = getattr(response, "language", "unknown")
            if not text and isinstance(response, dict):
                text = str(response.get("text", "")).strip()
                language = response.get("language", "unknown")

        return {
            "text": str(text).strip(),
            "avg_logprob": None,
            "language": language,
        }
    except Exception as e:
        print(f"OpenAI transcription failed: {e}")
        return None
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def transcribe_audio(audio_data):
    if STT_BACKEND == "openai":
        return transcribe_audio_openai(audio_data)
    return transcribe_audio_local(audio_data)


def _get_windows_process_name(pid):
    if not pid:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return f"pid-{pid}"
        try:
            size = wintypes.DWORD(1024)
            buf = ctypes.create_unicode_buffer(size.value)
            ok = kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size))
            if ok:
                exe = os.path.basename(buf.value)
                if exe.lower().endswith(".exe"):
                    exe = exe[:-4]
                return exe
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        pass
    return f"pid-{pid}"


def ensure_windows_focus_backend():
    global _win_uia, _win_uia_import_error_logged
    if not IS_WINDOWS:
        return False
    if _win_uia is not None:
        return True

    try:
        import uiautomation as uia
    except ImportError:
        if not _win_uia_import_error_logged:
            print("AUTO mode on Windows requires UI Automation package: pip install uiautomation")
            _win_uia_import_error_logged = True
        return False

    _win_uia = uia
    return True


def get_focused_element_windows():
    if not ensure_windows_focus_backend():
        return None, None, None, None, None, None

    try:
        control = _win_uia.GetFocusedControl()
        if control is None:
            return None, None, None, None, None, None

        pid = getattr(control, "ProcessId", 0)
        app_name = _get_windows_process_name(pid)
        role = getattr(control, "ControlTypeName", None) or "Unknown"
        subrole = getattr(control, "ClassName", None) or "None"
        ax_desc = getattr(control, "Name", None) or "None"

        title = "Unknown"
        try:
            top = control.GetTopLevelControl()
            top_name = getattr(top, "Name", None) if top is not None else None
            if top_name:
                title = top_name
            elif ax_desc and ax_desc != "None":
                title = ax_desc
        except Exception:
            if ax_desc and ax_desc != "None":
                title = ax_desc

        return app_name, role, title, "None", subrole, ax_desc
    except Exception as e:
        print(f"Windows focus check failed: {e}")
        return None, None, None, None, None, None


def get_focused_element():
    """
    Returns (app, role, title, selection, subrole, ax_desc) or (None, ...).
    """
    if IS_WINDOWS:
        return get_focused_element_windows()

    if not IS_MAC or not os.path.exists(GET_FOCUS_BIN):
        return None, None, None, None, None, None

    try:
        result = subprocess.run(
            [GET_FOCUS_BIN],
            capture_output=True,
            text=True,
            timeout=2,
        )
        output = result.stdout.strip()

        if "|" in output and "App:" in output:
            parts = output.split("|")

            def get_val(p):
                return p.split(":", 1)[1].strip() if ":" in p else "Unknown"

            app_part = get_val(parts[0])
            role_part = get_val(parts[1])
            title_part = get_val(parts[2]) if len(parts) > 2 else "Unknown"
            selection_part = get_val(parts[3]) if len(parts) > 3 else "None"
            subrole_part = get_val(parts[4]) if len(parts) > 4 else "None"
            ax_desc_part = get_val(parts[5]) if len(parts) > 5 else "None"
            return app_part, role_part, title_part, selection_part, subrole_part, ax_desc_part
    except Exception as e:
        print(f"Focus check failed: {e}")

    return None, None, None, None, None, None


def validate_context(app_name, role):
    if not app_name:
        return False
    if app_name in DISAPPROVED_APPS:
        return False
    if app_name in TRUSTED_APPS_WITHOUT_ROLE:
        return True
    if IS_WINDOWS:
        return role in WINDOWS_ALLOWED_ROLES
    return role in ALLOWED_ROLES


def manual_paste_target():
    """Return ("type" | "clipboard" | "blocked", focused app) for MANUAL mode on macOS."""
    if not (IS_MAC and CLIPBOARD_FALLBACK):
        return "type", None
    app, role, _, _, subrole, _ = get_focused_element()
    if not app or app == "Unknown":
        return "type", app  # focus check failed: keep the old behavior
    if subrole == "AXSecureTextField":
        return "blocked", app
    if app in TRUSTED_APPS_WITHOUT_ROLE:
        return "type", app
    if app == "loginwindow" or role in NON_TEXT_ROLES:
        return "clipboard", app
    return "type", app


def copy_to_clipboard(text):
    try:
        # pbcopy decodes stdin using the locale; force UTF-8 so Hebrew survives.
        proc = subprocess.run(
            ["pbcopy"],
            input=text.encode("utf-8"),
            env={**os.environ, "LC_CTYPE": "UTF-8"},
            timeout=2,
            check=False,
        )
        return proc.returncode == 0
    except Exception as e:
        print(f"Could not copy transcription to the clipboard: {e}")
        return False


def get_best_input_device():
    try:
        input_device = sd.default.device[0]
        if input_device is None or input_device < 0:
            for i, dev in enumerate(sd.query_devices()):
                if dev["max_input_channels"] > 0:
                    input_device = i
                    break
        if input_device is None or input_device < 0:
            return None, None

        input_device = int(input_device)
        dev_info = sd.query_devices(input_device, "input")
        return input_device, dev_info
    except Exception as e:
        print(f"Error finding input device: {e}")
        return None, None


def clean_text(text):
    text = re.sub(r"(?i)\s*Продолжение следует\.{3}.*$", "", text)
    text = text.strip()

    lower_text = text.lower()
    garbage_phrases = ["clears throat", "cough", "ahem"]
    garbage_len = sum(lower_text.count(phrase) * len(phrase) for phrase in garbage_phrases)
    hmm_len = lower_text.count("hmm") * len("hmm")

    if len(text) > 0 and (hmm_len / len(text)) > 0.6:
        return ""
    if len(text) > 0 and (garbage_len / len(text)) > 0.5:
        return ""
    return text


def _load_transcription_replacements():
    global _transcription_replacements, _transcription_replacements_mtime, _transcription_vocabulary
    if not os.path.exists(TRANSCRIPTION_REPLACEMENTS_FILE):
        _transcription_replacements = []
        _transcription_vocabulary = []
        _transcription_replacements_mtime = None
        return

    try:
        mtime = os.path.getmtime(TRANSCRIPTION_REPLACEMENTS_FILE)
    except OSError:
        _transcription_replacements = []
        _transcription_vocabulary = []
        _transcription_replacements_mtime = None
        return

    if _transcription_replacements_mtime == mtime:
        return

    rules = []
    vocabulary = []
    try:
        def normalize_rule_value(value):
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1].strip()
            return value

        def parse_rule_mode(options, line_num, line):
            mode = "exact"
            for option in options:
                token = option.strip()
                if not token:
                    continue
                key = token.lower()
                if key in {"all", "match_all"}:
                    mode = "all"
                    continue
                if key.startswith("mode="):
                    value = key.split("=", 1)[1].strip()
                    if value == "exact":
                        mode = "exact"
                    elif value in {"all", "match_all"}:
                        mode = "all"
                    else:
                        print(f"Invalid replacement mode on line {line_num}: {line}")
                    continue
                if key.startswith("match_all="):
                    value = key.split("=", 1)[1].strip()
                    if value in {"1", "true", "yes", "on"}:
                        mode = "all"
                    elif value in {"0", "false", "no", "off"}:
                        mode = "exact"
                    else:
                        print(f"Invalid match_all option on line {line_num}: {line}")
                    continue
                print(f"Unknown replacement option on line {line_num}: {line}")
            return mode

        with open(TRANSCRIPTION_REPLACEMENTS_FILE, "r", encoding="utf-8") as f:
            for line_num, raw in enumerate(f, 1):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if "=>" not in line:
                    # A bare term is a vocabulary hint only: no replacement.
                    term = normalize_rule_value(line)
                    if term:
                        vocabulary.append(term)
                    continue
                source_raw, right_side = line.split("=>", 1)
                right_parts = right_side.split("|")
                source = normalize_rule_value(source_raw)
                target = normalize_rule_value(right_parts[0]) if right_parts else ""
                mode = parse_rule_mode(right_parts[1:], line_num, line)
                if not source:
                    continue
                escaped_parts = [re.escape(part) for part in re.split(r"\s+", source) if part]
                if not escaped_parts:
                    continue
                source_pattern = r"\s+".join(escaped_parts)
                flags = re.IGNORECASE if mode == "all" else 0
                pattern = re.compile(rf"(?<!\w){source_pattern}(?!\w)", flags)
                rules.append((source, target, pattern, mode))
                if target:
                    vocabulary.append(target)
    except Exception as e:
        print(f"Failed to load transcription replacements: {e}")
        _transcription_replacements = []
        _transcription_vocabulary = []
        _transcription_replacements_mtime = None
        return

    rules.sort(key=lambda item: (-len(item[0]), 0 if item[3] == "exact" else 1))
    _transcription_replacements = rules
    _transcription_vocabulary = vocabulary
    _transcription_replacements_mtime = mtime


def vocabulary_prompt():
    if not ASR_VOCABULARY_PROMPT:
        return None
    _load_transcription_replacements()
    terms = []
    seen = set()
    for term in _transcription_vocabulary:
        key = term.lower()
        if term and key not in seen:
            seen.add(key)
            terms.append(term)
    if not terms:
        return None
    return f"Glossary: {', '.join(terms)}."


def apply_transcription_replacements(text):
    if not text:
        return text
    _load_transcription_replacements()
    for _, target, pattern, _ in _transcription_replacements:
        text = pattern.sub(target, text)
    return text


def send_message(current_app):
    if current_app in CMD_ENTER_APPS:
        keyboard_controller.hotkey("cmd" if IS_MAC else "ctrl", "enter")
    else:
        keyboard_controller.tap("enter")
    show_overlay_success()


def paste_content(content):
    text = content + " "
    if IS_WAYLAND:
        clipboard_start = time.perf_counter()
        log_event(
            "wayland_clipboard_start",
            text_chars=len(text),
            text_bytes=len(text.encode("utf-8")),
        )
        try:
            proc = subprocess.run(
                ["wl-copy", "--type", "text/plain;charset=utf-8"],
                input=text,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            log_event("wayland_clipboard_finished", success=False, error="wl-copy not found")
            print("Wayland text insertion requires wl-copy. Run setup_asr.py.")
            return False
        clipboard_time = time.perf_counter() - clipboard_start
        log_event(
            "wayland_clipboard_finished",
            success=proc.returncode == 0,
            returncode=proc.returncode,
            elapsed=round(clipboard_time, 4),
        )
        if proc.returncode != 0:
            details = (proc.stderr or proc.stdout or "unknown error").strip()
            print(f"Could not copy transcription to the Wayland clipboard: {details}")
            return False
        paste_hold_s = min(0.1, 0.01 + len(text.encode("utf-8")) * 0.0001)
        key_start = time.perf_counter()
        log_event(
            "wayland_paste_key_start",
            shortcut="shift+insert",
            hold_ms=round(paste_hold_s * 1000, 1),
        )
        keyboard_controller.hotkey("shift", "insert", hold_s=paste_hold_s)
        log_event(
            "wayland_paste_key_finished",
            shortcut="shift+insert",
            elapsed=round(time.perf_counter() - key_start, 4),
        )
        return True
    keyboard_controller.type_text(text)
    return True


_METER_WIDTH = 20
_METER_DB_MIN = -60.0
_METER_DB_MAX = 0.0


def print_level_meter(chunk):
    rms = np.sqrt(np.mean(chunk ** 2))
    db = 20 * np.log10(rms + 1e-9)
    ratio = (db - _METER_DB_MIN) / (_METER_DB_MAX - _METER_DB_MIN)
    bars = max(0, min(_METER_WIDTH, int(ratio * _METER_WIDTH)))
    meter = "\u2588" * bars + "\u2591" * (_METER_WIDTH - bars)
    print(f"\r  \U0001f3a4 {meter} {db:+5.1f} dB  ", end="", flush=True)


def clear_level_meter():
    print("\r" + " " * 40 + "\r", end="", flush=True)


def has_low_confidence(avg_logprob, threshold):
    return avg_logprob is not None and avg_logprob < threshold


def process_audio(audio_data, start_context=None, end_context=None, source_mode="auto"):
    global last_paste_time, SESSION_COUNTER

    queued_at = time.perf_counter()
    queued_duration = len(audio_data) / SAMPLE_RATE
    log_event(
        "processing_queued",
        mode=source_mode,
        duration=round(queued_duration, 2),
    )
    with processing_lock:
        lock_wait = time.perf_counter() - queued_at
        SESSION_COUNTER += 1

        start_app = "MANUAL"
        start_role = "manual"
        start_title = ""
        end_app = None
        end_role = None
        end_title = None

        duration = len(audio_data) / SAMPLE_RATE
        log_event(
            "processing_started",
            session=SESSION_COUNTER,
            mode=source_mode,
            duration=round(duration, 2),
            lock_wait=round(lock_wait, 4),
        )

        if source_mode == "auto":
            if not start_context or not end_context:
                log_drop("missing_context", duration=round(duration, 2))
                return

            start_app, start_role, start_title, _, _, _ = start_context
            end_app, end_role, end_title, _, _, _ = end_context

            if not validate_context(start_app, start_role):
                log_drop("context_rejected", app=start_app, role=start_role, duration=round(duration, 2))
                return

            if (start_app, start_role, start_title) != (end_app, end_role, end_title):
                print(f"Focus changed during speech ({start_app}:{start_title} -> {end_app}:{end_title}).")
                log_drop("focus_changed_during_speech", start_app=start_app, end_app=end_app, duration=round(duration, 2))
                return

        rms = np.sqrt(np.mean(audio_data ** 2))
        db_fs = 20 * np.log10(rms + 1e-9)
        if db_fs < ASR_ENERGY_THRESHOLD:
            log_drop("low_energy", db_fs=round(db_fs, 1), threshold=ASR_ENERGY_THRESHOLD, duration=round(duration, 2))
            return

        try:
            start_time = time.perf_counter()
            log_event(
                "transcription_started",
                session=SESSION_COUNTER,
                mode=source_mode,
                backend=STT_BACKEND,
                duration=round(duration, 2),
            )
            result = transcribe_audio(audio_data)
            inference_time = time.perf_counter() - start_time
            log_event(
                "transcription_finished",
                session=SESSION_COUNTER,
                mode=source_mode,
                backend=STT_BACKEND,
                duration=round(duration, 2),
                inference_time=round(inference_time, 4),
                success=bool(result),
            )
            if not result:
                log_drop("transcription_empty", duration=round(duration, 2))
                return

            raw_text = str(result.get("text", "")).strip()
            text = apply_transcription_replacements(clean_text(raw_text))
            avg_logprob = result.get("avg_logprob")
            no_speech_prob = result.get("no_speech_prob")
            compression = result.get("compression_ratio")

            if not text or text.lower() == "you":
                log_drop("garbage_text", raw_text=raw_text, avg_logprob=avg_logprob, duration=round(duration, 2))
                return

            if compression is not None and compression > ASR_MAX_COMPRESSION_RATIO:
                print(f"Dropped repetitive transcription (compression ratio {compression:.1f}).")
                log_drop("repetition_loop", raw_text=raw_text[:200], compression_ratio=round(compression, 2), duration=round(duration, 2))
                show_overlay_text("LOOP DROPPED", "red")
                return

            action_type = "PASTE"
            action_payload = text

            if source_mode == "auto":
                current_app, current_role, current_title, _, _, _ = get_focused_element()
                if (current_app, current_role, current_title) != (end_app, end_role, end_title):
                    print(f"Focus moved ({end_app}:{end_title} -> {current_app}:{current_title}).")
                    log_drop("focus_changed_post_transcription", text=text, end_app=end_app, current_app=current_app, duration=round(duration, 2))
                    return

                can_send = (time.time() - last_paste_time) < ASR_SEND_WINDOW_DURATION_S
                available_tools = ["insert_text"] + (["send_message"] if can_send else [])

                should_use_engine = (
                    context_engine is not None
                    and len(available_tools) > 1
                    and duration <= TOOL_INSTRUCTION_DURATION
                )

                if should_use_engine:
                    if has_low_confidence(avg_logprob, ASR_COMMAND_THRESHOLD):
                        action_type = "IGNORE"
                    else:
                        ce_action, ce_payload = context_engine.process(text, allowed_tools=available_tools)
                        if ce_action == "tool":
                            action_type = "TOOL"
                            action_payload = ce_payload
                        elif has_low_confidence(avg_logprob, ASR_DICTATION_THRESHOLD):
                            action_type = "IGNORE"
                        else:
                            action_payload = ce_payload
                elif has_low_confidence(avg_logprob, ASR_DICTATION_THRESHOLD):
                    action_type = "IGNORE"
            else:
                if not IS_LINUX and has_low_confidence(avg_logprob, ASR_DICTATION_THRESHOLD):
                    action_type = "IGNORE"

            if action_type == "IGNORE":
                log_drop("low_confidence", text=text, avg_logprob=avg_logprob, threshold=ASR_DICTATION_THRESHOLD, duration=round(duration, 2))
                return

            if action_type == "TOOL":
                if action_payload == "send_message":
                    send_message(start_app)
                return

            delivery, focus_app = manual_paste_target() if source_mode == "manual" else ("type", None)
            if delivery == "blocked":
                print(f"Not pasted: a password field has focus ({focus_app}).")
                log_drop("password_field", app=focus_app, duration=round(duration, 2))
                show_overlay_text("NOT PASTED", "red")
                return

            paste_start = time.perf_counter()
            log_event(
                "paste_started",
                session=SESSION_COUNTER,
                mode=source_mode,
                delivery=delivery,
                text_chars=len(action_payload),
                text_bytes=len(action_payload.encode("utf-8")),
            )
            if delivery == "clipboard":
                paste_success = copy_to_clipboard(action_payload)
                if paste_success:
                    print(f"No text field focused ({focus_app}); copied to clipboard.")
                    show_overlay_text("COPIED ⌘V", "green")
            else:
                paste_success = paste_content(action_payload)
            paste_time = time.perf_counter() - paste_start
            log_event(
                "paste_finished",
                session=SESSION_COUNTER,
                mode=source_mode,
                delivery=delivery,
                success=bool(paste_success),
                elapsed=round(paste_time, 4),
            )
            if paste_success and delivery == "type":
                last_paste_time = time.time()

            conf_part = f"conf={avg_logprob:.3f}" if avg_logprob is not None else "conf=n/a"
            print(
                f"OK #{SESSION_COUNTER} mode={source_mode} backend={STT_BACKEND} "
                f"dur={duration:.2f}s {conf_part} infer={inference_time:.2f}s"
            )
            log_event(
                "transcription",
                session=SESSION_COUNTER,
                mode=source_mode,
                backend=STT_BACKEND,
                text=action_payload,
                duration=round(duration, 2),
                language=result.get("language"),
                avg_logprob=avg_logprob,
                no_speech_prob=no_speech_prob,
                compression_ratio=compression,
                inference_time=round(inference_time, 2),
                paste_success=bool(paste_success),
                paste_time=round(paste_time, 4),
                delivery=delivery,
                app=start_app,
            )

        except Exception as e:
            print(f"Transcription failed: {e}")
            log_event("transcription_error", error=str(e))


def auto_mode_supported():
    if IS_MAC:
        return os.path.exists(GET_FOCUS_BIN)
    if IS_WINDOWS:
        return ensure_windows_focus_backend()
    return False


class VADAudio:
    def __init__(self, callback):
        self.callback = callback
        self.buffer_queue = queue.Queue()
        self.manual_recording = False
        self.manual_buffer = []
        self._current_device = None
        self._current_device_name = None
        self._current_system_input_device = None
        self._pending_system_input_device = None
        self._refresh_device_list = False
        self._mode_changed = threading.Event()
        self._recording_generation = 0
        self._manual_stopping = False

    def notify_mode_changed(self):
        self._mode_changed.set()

    def cancel_manual_recording(self):
        if not self.manual_recording:
            return
        self._recording_generation += 1
        self._manual_stopping = False
        self.manual_recording = False
        self.manual_buffer = []
        stop_manual_recording_overlay()
        clear_level_meter()
        restore_output_audio()
        print("Recording cancelled.")
        log_event("recording_cancelled")
        show_overlay_text("CANCELLED", "red")

    def start_manual_recording(self):
        self._recording_generation += 1
        self._manual_stopping = False
        self.manual_buffer = []
        self.manual_recording = True
        duck_output_audio()
        print("Manual recording started.")
        device_name = self._current_device_name
        if not device_name:
            _, dev_info = get_best_input_device()
            if dev_info is not None:
                device_name = str(dev_info["name"])
        log_event("recording_start", device=device_name)
        start_manual_recording_overlay(device_name)

    def stop_manual_recording(self):
        if not self.manual_recording or self._manual_stopping:
            return

        self._manual_stopping = True
        stop_manual_recording_overlay()
        show_overlay_text(
            "REC STOP",
            "green",
            kind="rec-stop",
            detail=self._current_device_name or "Microphone",
        )
        log_event("recording_stop", tail_ms=MANUAL_STOP_TAIL_MS)

        generation = self._recording_generation
        if MANUAL_STOP_TAIL_MS <= 0:
            self._finish_manual_recording(generation)
            return
        timer = threading.Timer(MANUAL_STOP_TAIL_MS / 1000.0, self._finish_manual_recording, args=(generation,))
        timer.daemon = True
        timer.start()

    def _finish_manual_recording(self, generation):
        if generation != self._recording_generation or not self._manual_stopping:
            return

        self._manual_stopping = False
        self.manual_recording = False
        clear_level_meter()
        restore_output_audio()

        if not self.manual_buffer:
            print("Manual recording empty.")
            return

        full_audio = np.concatenate(self.manual_buffer)
        self.manual_buffer = []

        duration = len(full_audio) / SAMPLE_RATE
        if duration < (MIN_SPEECH_DURATION_MS / 1000.0):
            print("Manual recording too short.")
            return

        threading.Thread(
            target=self.callback,
            args=(full_audio, None, None, "manual"),
            daemon=True,
        ).start()

    def read_audio(self):
        def audio_callback(indata, _frames, _time_info, status):
            if status:
                print(status, file=sys.stderr)
            self.buffer_queue.put(indata.copy())

        while True:
            if MODE == "off":
                self._current_device = None
                self._current_device_name = None
                self._current_system_input_device = None
                self._mode_changed.wait()
                self._mode_changed.clear()
                continue

            if self._refresh_device_list:
                _refresh_sounddevice_devices()
                self._refresh_device_list = False

            input_device, dev_info = get_best_input_device()
            if input_device is None:
                print("No microphone found. Retrying in 2s...")
                time.sleep(2)
                continue

            self._current_device = input_device
            self._current_device_name = str(dev_info["name"])
            self._current_system_input_device = _macos_default_input_device() if IS_MAC else None
            self._pending_system_input_device = None
            print(f"Input device: {dev_info['name']}")
            log_event("device_opened", device=dev_info["name"])

            try:
                with sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    device=input_device,
                    channels=1,
                    callback=audio_callback,
                    blocksize=512,
                ):
                    print("Listening...")
                    self.process_stream()
            except sd.PortAudioError as e:
                self._current_device_name = None
                print(f"Audio device error: {e}")
                log_event("device_error", error=str(e))
                time.sleep(1)

            # Drain stale buffers before reopening
            while not self.buffer_queue.empty():
                try:
                    self.buffer_queue.get_nowait()
                except queue.Empty:
                    break
            if MODE == "off":
                print("Microphone: OFF")
            else:
                print("Reopening audio stream...")

    def _device_changed(self, allow_reopen=True):
        if IS_MAC:
            system_device = _macos_default_input_device()
            if system_device is not None:
                if self._current_system_input_device is None:
                    self._current_system_input_device = system_device
                elif system_device != self._current_system_input_device:
                    if self._pending_system_input_device != system_device:
                        self._pending_system_input_device = system_device
                        log_event(
                            "default_input_changed",
                            previous_device_id=self._current_system_input_device,
                            device_id=system_device,
                        )
                    if allow_reopen:
                        self._refresh_device_list = True
                        return True
                else:
                    self._pending_system_input_device = None

        nd, _ = get_best_input_device()
        if nd is not None and nd != self._current_device:
            if allow_reopen:
                log_event("device_changed", previous_device=self._current_device, device=nd)
                return True
        return False

    def process_stream(self):
        triggered = False
        speech_buffer = []
        silence_counter = 0
        start_context = (None, None, None, None, None, None)
        ring_buffer = collections.deque(maxlen=max(1, int(SPEECH_PAD_MS / 32)))
        auto_active_prev = False
        next_device_check = time.monotonic() + 2.0

        while True:
            try:
                chunk = self.buffer_queue.get(timeout=2)
            except queue.Empty:
                if MODE == "off":
                    if _vad_model is not None:
                        _vad_model.reset_states()
                    return
                if self._device_changed(allow_reopen=not self.manual_recording and not triggered):
                    return
                next_device_check = time.monotonic() + 2.0
                continue

            if MODE == "off":
                if _vad_model is not None:
                    _vad_model.reset_states()
                return

            chunk_flat = chunk.flatten()
            now = time.monotonic()
            if now >= next_device_check:
                if self._device_changed(allow_reopen=not self.manual_recording and not triggered):
                    return
                next_device_check = now + 2.0

            auto_active = MODE == "auto" and AUTO_ASR_ENABLED

            if not auto_active:
                if auto_active_prev and _vad_model is not None:
                    _vad_model.reset_states()
                auto_active_prev = False

                if triggered:
                    triggered = False
                    speech_buffer = []
                    silence_counter = 0
                    ring_buffer.clear()

                if MODE == "manual" and self.manual_recording:
                    self.manual_buffer.append(chunk_flat)
                    print_level_meter(chunk_flat)
                continue

            if _vad_model is None and not ensure_vad_model():
                continue

            auto_active_prev = True
            speech_prob = _vad_model.process(chunk_flat)
            silence_wait_ms = SILENCE_WAIT_MS.get(SILENCE_WAIT, SILENCE_WAIT_MS["normal"])

            if triggered:
                speech_buffer.append(chunk_flat)
                if speech_prob < VAD_NEGATIVE_THRESHOLD:
                    silence_counter += 32
                else:
                    silence_counter = 0

                if silence_counter > silence_wait_ms:
                    triggered = False
                    end_context = get_focused_element()

                    chunks_per_ms = 1 / 32.0
                    chunks_to_keep = int(5 * chunks_per_ms)
                    silence_chunks = int(silence_wait_ms * chunks_per_ms)
                    trim_amount = max(0, silence_chunks - chunks_to_keep)
                    if trim_amount > 0 and trim_amount < len(speech_buffer):
                        speech_buffer = speech_buffer[:-trim_amount]

                    if speech_buffer:
                        full_audio = np.concatenate(speech_buffer)
                        duration = len(full_audio) / SAMPLE_RATE
                        if duration >= (MIN_SPEECH_DURATION_MS / 1000.0):
                            threading.Thread(
                                target=self.callback,
                                args=(full_audio, start_context, end_context, "auto"),
                                daemon=True,
                            ).start()
                        else:
                            log_drop("too_short", duration=round(duration, 2), min_duration=MIN_SPEECH_DURATION_MS / 1000.0)

                    speech_buffer = []
                    silence_counter = 0
            else:
                ring_buffer.append(chunk_flat)
                if speech_prob > VAD_POSITIVE_THRESHOLD:
                    triggered = True
                    start_context = get_focused_element()
                    speech_buffer = list(ring_buffer)
                    speech_buffer.append(chunk_flat)
                    silence_counter = 0


def toggle_mode():
    global MODE, AUTO_ASR_ENABLED

    if MODE == "manual":
        if vad_audio and vad_audio.manual_recording:
            vad_audio.stop_manual_recording()

        if not auto_mode_supported():
            if IS_WINDOWS:
                print("AUTO mode unavailable; switching to OFF. Install UIA with: pip install uiautomation")
            else:
                print("AUTO mode unsupported; switching to OFF.")
            MODE = "off"
            AUTO_ASR_ENABLED = False
            print("Mode: OFF")
            log_event("mode_change", mode="off")
            show_mode_overlay("MODE: OFF", "red")
            return

        if not ensure_vad_model():
            print("AUTO mode unavailable: VAD initialization failed.")
            show_overlay_text("AUTO unavailable", "red")
            return

        MODE = "auto"
        AUTO_ASR_ENABLED = True
        print("Mode: AUTO")
        log_event("mode_change", mode="auto")
        show_mode_overlay("MODE: AUTO", "green")
    elif MODE == "auto":
        MODE = "off"
        AUTO_ASR_ENABLED = False
        print("Mode: OFF")
        log_event("mode_change", mode="off")
        show_mode_overlay("MODE: OFF", "red")
    else:
        MODE = "manual"
        AUTO_ASR_ENABLED = True
        if vad_audio:
            vad_audio.notify_mode_changed()
        print("Mode: MANUAL")
        log_event("mode_change", mode="manual")
        show_mode_overlay("MODE: MANUAL", "red")


def on_press(key):
    global AUTO_ASR_ENABLED

    try:
        key_name = _key_name(key)

        if key_name == CANCEL_KEY:
            if MODE == "manual" and vad_audio and vad_audio.manual_recording:
                vad_audio.cancel_manual_recording()
            return

        if key_name == STOP_KEY and MODE == "manual" and vad_audio and vad_audio.manual_recording:
            vad_audio.stop_manual_recording()
            return

        if key_name == MODE_KEY:
            toggle_mode()
            return

        if key_name != ACTION_KEY:
            return

        if MODE == "auto":
            AUTO_ASR_ENABLED = not AUTO_ASR_ENABLED
            state_text = "AUTO: ON" if AUTO_ASR_ENABLED else "AUTO: OFF"
            color = "green" if AUTO_ASR_ENABLED else "red"
            print(state_text)
            show_overlay_text(state_text, color)
            return

        if vad_audio is None:
            return

        if MODE == "off":
            show_mode_overlay("MODE: OFF", "red")
            return

        if not vad_audio.manual_recording:
            vad_audio.start_manual_recording()
        else:
            vad_audio.stop_manual_recording()

    except AttributeError:
        pass


def parse_args():
    parser = argparse.ArgumentParser(description="Global ASR (manual + auto)")
    parser.add_argument(
        "--stt-backend",
        choices=["local", "openai"],
        default=os.getenv("STT_BACKEND", "local"),
        help="Speech-to-text backend.",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="auto",
        help="Language code (e.g. en, fr). Default: auto.",
    )
    parser.add_argument(
        "--openai-model",
        type=str,
        default=os.getenv("OPENAI_WHISPER_MODEL", "whisper-1"),
        help="OpenAI transcription model (used when --stt-backend openai).",
    )
    parser.add_argument(
        "--openai-prompt",
        type=str,
        default=os.getenv("OPENAI_WHISPER_PROMPT", ""),
        help="Optional prompt/hint for OpenAI transcription.",
    )
    parser.add_argument(
        "--silence-wait",
        choices=sorted(SILENCE_WAIT_MS),
        default=SILENCE_WAIT if SILENCE_WAIT in SILENCE_WAIT_MS else "normal",
        help="AUTO mode silence timeout before ending the current speech chunk.",
    )
    parser.add_argument(
        "--duck-output-audio",
        action=argparse.BooleanOptionalAction,
        default=AUDIO_DUCKING_ENABLED,
        help="macOS only: lower system output volume during manual recording. Use --no-duck-output-audio to disable.",
    )
    parser.add_argument(
        "--duck-output-volume",
        type=int,
        default=AUDIO_DUCK_OUTPUT_VOLUME,
        help="macOS only: output volume percent while manual recording is active.",
    )
    parser.add_argument(
        "--duck-fade-ms",
        type=int,
        default=AUDIO_DUCK_FADE_MS,
        help="macOS only: fade duration in milliseconds for lowering/restoring output audio.",
    )
    parser.add_argument("--context", action="store_true", help="Enable Context Engine in AUTO mode.")
    return parser.parse_args()


def print_startup_intro():
    print("Global ASR")
    print("")
    print("Controls")
    print(f"- {MODE_KEY}: cycle mode (MANUAL -> AUTO -> OFF)")
    print(f"- {ACTION_KEY} in AUTO: toggle auto listening ON/OFF")
    print(f"- {ACTION_KEY} in MANUAL: start/stop recording")
    print(f"- {STOP_KEY} in MANUAL: stop recording")
    print(f"- {CANCEL_KEY} in MANUAL: cancel recording")
    print("")
    print("Modes")
    print("- AUTO: VAD detects speech and transcribes automatically.")
    print("        Also validates focused UI context before insertion.")
    print("- MANUAL: records only between start/stop keypresses, then transcribes once.")
    print("- OFF: closes the microphone until the mode changes.")
    print("")
    print(f"Current mode: {MODE.upper()}")
    if MODE == "manual":
        print("Started in MANUAL mode.")
    if IS_WINDOWS:
        print("Windows AUTO mode requires: pip install uiautomation")
    print(f"STT backend: {STT_BACKEND}")
    if IS_MAC:
        duck_state = "ON" if AUDIO_DUCKING_ENABLED else "OFF"
        print(
            f"Audio ducking: {duck_state} "
            f"(output volume {AUDIO_DUCK_OUTPUT_VOLUME}, fade {AUDIO_DUCK_FADE_MS}ms)"
        )
    if STT_BACKEND == "openai":
        print(f"OpenAI model: {OPENAI_MODEL}")


def init_optional_context_engine(enable_context):
    global context_engine
    if not enable_context:
        context_engine = None
        print("Context engine: OFF")
        return

    try:
        from context_engine import ContextEngine
    except Exception as e:
        print(f"Context engine unavailable: {e}")
        context_engine = None
        return

    try:
        context_engine = ContextEngine()
        context_engine.start_server()
        print("Context engine: ON")
    except Exception as e:
        print(f"Failed to start context engine: {e}")
        context_engine = None


def _cleanup():
    restore_output_audio()
    stop_manual_recording_overlay()
    cleanup_stale_recording_overlays()
    if context_engine:
        try:
            context_engine.stop_server()
        except Exception:
            pass
    log_event("shutdown")
    _close_log()


def main():
    global SELECTED_LANGUAGE, STT_BACKEND, OPENAI_MODEL, OPENAI_PROMPT, SILENCE_WAIT, vad_audio
    global AUDIO_DUCKING_ENABLED, AUDIO_DUCK_OUTPUT_VOLUME, AUDIO_DUCK_FADE_MS, keyboard_controller

    args = parse_args()
    SELECTED_LANGUAGE = args.lang
    STT_BACKEND = args.stt_backend
    OPENAI_MODEL = args.openai_model
    OPENAI_PROMPT = args.openai_prompt
    SILENCE_WAIT = args.silence_wait
    AUDIO_DUCKING_ENABLED = IS_MAC and bool(args.duck_output_audio)
    AUDIO_DUCK_OUTPUT_VOLUME = max(0, min(100, int(args.duck_output_volume)))
    AUDIO_DUCK_FADE_MS = max(0, min(2000, int(args.duck_fade_ms)))

    _open_log()
    atexit.register(_cleanup)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    print_startup_intro()
    log_event("startup", mode=MODE, backend=STT_BACKEND)

    init_optional_context_engine(args.context)

    if STT_BACKEND == "local" and not ensure_local_backend():
        sys.exit(1)

    if STT_BACKEND == "openai" and not ensure_openai_backend():
        sys.exit(1)

    cleanup_stale_recording_overlays()
    show_mode_overlay("MODE: MANUAL", "red")

    try:
        if IS_WAYLAND:
            keyboard_controller = WaylandKeyboardAdapter()
            listener = WaylandKeyboardListener(
                on_press,
                {ACTION_KEY, MODE_KEY, CANCEL_KEY, STOP_KEY},
            )
            print("Keyboard backend: Wayland evdev/uinput")
        else:
            keyboard_controller = PynputKeyboardAdapter()
            listener = Listener(on_press=on_press)
            print("Keyboard backend: pynput")
    except (OSError, RuntimeError) as e:
        print(f"Keyboard backend unavailable: {e}")
        sys.exit(1)
    listener.start()
    warn_if_secure_input_active()

    vad_audio = VADAudio(callback=process_audio)

    try:
        vad_audio.read_audio()
    except KeyboardInterrupt:
        print("\nStopping...")
        listener.stop()


if __name__ == "__main__":
    main()
