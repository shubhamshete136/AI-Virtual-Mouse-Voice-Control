"""
controller.py

Centralizes every OS-level action the gesture/voice pipeline can trigger:
mouse, keyboard, window/application, browser, and system control (volume,
brightness, screenshot, lock). Routing every action through one class
keeps the voice-command dispatch in virtual_mouse.py a simple lookup
table instead of a wall of ad-hoc pyautogui calls scattered through the
file, and gives every action the same locking/error-handling contract.

Design note: gesture/voice *recognition* (classify_gesture, offline ASR,
intent matching) stays in virtual_mouse.py - this class only owns the
*action* side, once something has already been recognized. Merging
recognition and control into one class would make it a god-object doing
two unrelated jobs; keeping them separate is why the SVM/rule-based
classifier swap earlier didn't need to touch this file at all, and vice
versa.

Platform notes: mouse/keyboard/scroll are cross-platform via pyautogui.
Volume uses pyautogui's media keys (Windows / most Linux desktop
environments; logs a message rather than raising where unsupported).
Brightness uses the optional `screen-brightness-control` package -
guarded, not a hard dependency, since it's Windows/Linux-only and the
rest of the system should keep working without it. "Open application"
and "lock" are platform-dispatched; this project's existing hotkeys
(win+*, alt+f4) already assume a Windows-shaped desktop, so Windows is
the primary target with Linux/macOS best-effort fallbacks.
"""

import os
import platform
import subprocess
import time

import pyautogui

try:
    import screen_brightness_control as sbc
    BRIGHTNESS_AVAILABLE = True
except ImportError:
    BRIGHTNESS_AVAILABLE = False

PLATFORM = platform.system()  # 'Windows', 'Linux', 'Darwin'


class Controller:
    """Gesture/voice-triggered system control surface.

    All methods return True/False (succeeded/failed) and never raise -
    a failed action (missing app, unsupported platform, no display)
    should never take down the gesture loop or the voice thread.
    """

    def __init__(self, action_lock=None, logger=None):
        self._lock = action_lock
        self._log = logger or (lambda msg: print(msg, flush=True))

    def _run(self, label, fn, *args, **kwargs):
        try:
            if self._lock is not None:
                with self._lock:
                    fn(*args, **kwargs)
            else:
                fn(*args, **kwargs)
            return True
        except Exception as e:
            self._log(f"[CONTROLLER] {label} failed: {e}")
            return False

    # ---------------- Mouse ----------------

    def move_cursor(self, x, y):
        return self._run("move_cursor", pyautogui.moveTo, x, y, duration=0)

    def left_click(self):
        return self._run("left_click", pyautogui.click)

    def double_click(self):
        return self._run("double_click", pyautogui.doubleClick)

    def right_click(self):
        return self._run("right_click", pyautogui.click, button="right")

    def scroll(self, amount):
        return self._run("scroll", pyautogui.scroll, amount)

    def scroll_up(self, amount=5):
        return self.scroll(amount)

    def scroll_down(self, amount=5):
        return self.scroll(-amount)

    def drag_start(self):
        return self._run("drag_start", pyautogui.mouseDown, button="left")

    def drag_end(self):
        return self._run("drag_end", pyautogui.mouseUp, button="left")

    def mouse_back(self):
        # Standard back-navigation shortcut (browsers, file explorers)
        # rather than relying on a physical extra mouse button.
        return self._run("mouse_back", pyautogui.hotkey, "alt", "left")

    def mouse_forward(self):
        return self._run("mouse_forward", pyautogui.hotkey, "alt", "right")

    # ---------------- Keyboard ----------------

    def copy(self):
        return self._run("copy", pyautogui.hotkey, "ctrl", "c")

    def paste(self):
        return self._run("paste", pyautogui.hotkey, "ctrl", "v")

    def cut(self):
        return self._run("cut", pyautogui.hotkey, "ctrl", "x")

    def undo(self):
        return self._run("undo", pyautogui.hotkey, "ctrl", "z")

    def redo(self):
        return self._run("redo", pyautogui.hotkey, "ctrl", "y")

    def select_all(self):
        return self._run("select_all", pyautogui.hotkey, "ctrl", "a")

    def enter(self):
        return self._run("enter", pyautogui.press, "enter")

    def escape(self):
        return self._run("escape", pyautogui.press, "esc")

    # ---------------- Browser ----------------

    def new_tab(self):
        return self._run("new_tab", pyautogui.hotkey, "ctrl", "t")

    def close_tab(self):
        return self._run("close_tab", pyautogui.hotkey, "ctrl", "w")

    def refresh(self):
        return self._run("refresh", pyautogui.press, "f5")

    def next_tab(self):
        return self._run("next_tab", pyautogui.hotkey, "ctrl", "tab")

    def previous_tab(self):
        return self._run("previous_tab", pyautogui.hotkey, "ctrl", "shift", "tab")

    def address_bar(self):
        return self._run("address_bar", pyautogui.hotkey, "ctrl", "l")

    # ---------------- Window / application ----------------

    _APP_COMMANDS = {
        "Windows": {
            "chrome": "start chrome",
            "vscode": "code",
            "notepad": "notepad",
            "calculator": "calc",
            "file_explorer": "explorer",
        },
        "Linux": {
            "chrome": "google-chrome",
            "vscode": "code",
            "notepad": "gedit",
            "calculator": "gnome-calculator",
            "file_explorer": "xdg-open .",
        },
        "Darwin": {
            "chrome": "open -a 'Google Chrome'",
            "vscode": "open -a 'Visual Studio Code'",
            "notepad": "open -a TextEdit",
            "calculator": "open -a Calculator",
            "file_explorer": "open .",
        },
    }

    def open_app(self, name):
        cmd = self._APP_COMMANDS.get(PLATFORM, {}).get(name)
        if cmd is None:
            self._log(f"[CONTROLLER] open_app: no launch command for '{name}' on {PLATFORM}")
            return False
        try:
            subprocess.Popen(cmd, shell=True)
            return True
        except Exception as e:
            self._log(f"[CONTROLLER] open_app({name}) failed: {e}")
            return False

    def close_app(self):
        return self._run("close_app", pyautogui.hotkey, "alt", "f4")

    def minimize(self):
        if PLATFORM == "Windows":
            return self._run("minimize", pyautogui.hotkey, "win", "down")
        return self._run("minimize", pyautogui.hotkey, "ctrl", "h")

    def maximize(self):
        if PLATFORM == "Windows":
            return self._run("maximize", pyautogui.hotkey, "win", "up")
        return self._run("maximize", pyautogui.hotkey, "ctrl", "cmd", "f")

    # ---------------- System ----------------

    def volume_up(self):
        return self._run("volume_up", pyautogui.press, "volumeup")

    def volume_down(self):
        return self._run("volume_down", pyautogui.press, "volumedown")

    def mute(self):
        return self._run("mute", pyautogui.press, "volumemute")

    def brightness_up(self, step=10):
        return self._brightness_delta(step)

    def brightness_down(self, step=10):
        return self._brightness_delta(-step)

    def _brightness_delta(self, step):
        if not BRIGHTNESS_AVAILABLE:
            self._log("[CONTROLLER] brightness control unavailable - install 'screen-brightness-control'")
            return False
        try:
            current = sbc.get_brightness(display=0)[0]
            sbc.set_brightness(max(0, min(100, current + step)))
            return True
        except Exception as e:
            self._log(f"[CONTROLLER] brightness change failed: {e}")
            return False

    def set_brightness(self, pct):
        if not BRIGHTNESS_AVAILABLE:
            self._log("[CONTROLLER] brightness control unavailable - install 'screen-brightness-control'")
            return False
        try:
            sbc.set_brightness(max(0, min(100, pct)))
            return True
        except Exception as e:
            self._log(f"[CONTROLLER] set_brightness failed: {e}")
            return False

    def screenshot(self, save_path=None):
        try:
            img = pyautogui.screenshot()
            if save_path is None:
                save_path = os.path.join(
                    os.path.expanduser("~"), f"screenshot_{int(time.time())}.png"
                )
            img.save(save_path)
            self._log(f"[CONTROLLER] screenshot saved to {save_path}")
            return True
        except Exception as e:
            self._log(f"[CONTROLLER] screenshot failed: {e}")
            return False

    def lock(self):
        try:
            if PLATFORM == "Windows":
                import ctypes
                ctypes.windll.user32.LockWorkStation()
            elif PLATFORM == "Linux":
                subprocess.Popen(["loginctl", "lock-session"])
            elif PLATFORM == "Darwin":
                subprocess.Popen([
                    "/System/Library/CoreServices/Menu Extras/User.menu/Contents/Resources/CGSession",
                    "-suspend",
                ])
            else:
                self._log(f"[CONTROLLER] lock: unsupported platform {PLATFORM}")
                return False
            return True
        except Exception as e:
            self._log(f"[CONTROLLER] lock failed: {e}")
            return False

    def open_settings(self):
        try:
            if PLATFORM == "Windows":
                subprocess.Popen("start ms-settings:", shell=True)
            elif PLATFORM == "Linux":
                subprocess.Popen(["gnome-control-center"])
            elif PLATFORM == "Darwin":
                subprocess.Popen(["open", "-a", "System Preferences"])
            else:
                self._log(f"[CONTROLLER] open_settings: unsupported platform {PLATFORM}")
                return False
            return True
        except Exception as e:
            self._log(f"[CONTROLLER] open_settings failed: {e}")
            return False
