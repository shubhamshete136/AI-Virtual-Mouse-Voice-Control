from flask import Flask, render_template, jsonify, Response, request, redirect, url_for, make_response
import atexit
import collections
import subprocess
import sys
import os
import threading
import logging
import psutil
import time
import json
import re
import secrets
from functools import wraps
from urllib.parse import urlparse

import auth

# static_folder=None: Flask's default /static route is NOT behind
# login_required, and the live camera frame is written to static/. With the
# default, anyone who could reach the port could download
# /static/live_frame.jpg without logging in. The dashboard is a single
# self-contained template, so no public static route is needed.
app = Flask(__name__, static_folder=None)
# Random per-process secret; only used for Flask's own CSRF-adjacent
# needs. The actual session identity lives in auth.py's signed/opaque
# tokens (stored in a cookie below), not in Flask's default session,
# so restarting the process doesn't silently trust an old cookie.
app.secret_key = secrets.token_hex(32)

SESSION_COOKIE = "vm_session"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VM_SCRIPT = os.path.join(BASE_DIR, "virtual_mouse.py")

LIVE_FRAME_PATH = os.path.join(BASE_DIR, "static", "live_frame.jpg")


# ---------------------------------------------------------------------
# Request hooks
# ---------------------------------------------------------------------

@app.before_request
def _reject_cross_site_writes():
    """State-changing requests must come from this site. SameSite=Lax on
    the cookie already blocks most cross-site POSTs; this also rejects a
    request whose Origin header names another host."""
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        origin = request.headers.get("Origin")
        if origin and origin != "null":
            if urlparse(origin).netloc != request.host:
                return jsonify({"error": "cross_site_request_rejected"}), 403
        elif origin == "null":
            return jsonify({"error": "cross_site_request_rejected"}), 403
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            return jsonify({"error": "cross_site_request_rejected"}), 403


@app.after_request
def _security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    resp.headers.setdefault("Cache-Control", "no-store")
    return resp


def login_required(view_fn):
    """Gate a route behind admin authentication. Every dashboard/engine
    route is wrapped with this - there is no unauthenticated path to the
    live camera feed or to starting/stopping the engine, since either one
    is exactly the "only admins" boundary the hospital/industry use case
    requires.

    Page requests are redirected to /login. API and stream requests get a
    401 JSON/plain response instead: a redirect to an HTML page made the
    dashboard's fetch() fail with an unreadable JSON error after a session
    expired."""
    @wraps(view_fn)
    def wrapped(*args, **kwargs):
        token = request.cookies.get(SESSION_COOKIE)
        username = auth.validate_session(token) if token else None
        if not username:
            if request.path.startswith("/api/") or request.path == "/video_feed":
                return jsonify({
                    "error": "authentication_required",
                    "login_url": url_for("login")
                }), 401
            return redirect(url_for("login", next=request.path))
        request.admin_username = username
        return view_fn(*args, **kwargs)
    return wrapped


def _safe_next(target):
    """Only allow same-site relative redirects after login (an unchecked
    ?next= was an open redirect)."""
    if (
        target
        and target.startswith("/")
        and not target.startswith("//")
        and "\\" not in target
    ):
        return target
    return url_for("index")


@app.route("/login", methods=["GET", "POST"])
def login():
    if not auth.is_configured():
        # First-run: no admin account exists yet. Fail closed rather than
        # silently granting access - operators must run
        # `python auth.py --set-admin` once before the dashboard is usable.
        return (
            "<h2>No admin account is configured.</h2>"
            "<p>On the server machine, run:</p>"
            "<pre>python auth.py --set-admin</pre>"
            "<p>then reload this page.</p>",
            503
        )

    error = None
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if auth.verify(username, password, source="dashboard"):
            token = auth.create_session(username)
            resp = make_response(redirect(_safe_next(request.args.get("next"))))
            resp.set_cookie(
                SESSION_COOKIE, token, httponly=True, samesite="Lax",
                secure=request.is_secure
            )
            return resp
        error = "Invalid username/password, or account temporarily locked."

    return render_template("login.html", error=error) if _has_template("login.html") else _fallback_login_page(error)


def _has_template(name):
    tpl_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
    return os.path.exists(os.path.join(tpl_dir, name))


def _fallback_login_page(error):
    from markupsafe import escape
    err_html = f'<p style="color:#c0392b">{escape(error)}</p>' if error else ""
    return f"""
    <html><head><title>Admin Login - AI Virtual Mouse</title></head>
    <body style="font-family:sans-serif;max-width:360px;margin:80px auto;">
      <h2>Admin Login</h2>
      {err_html}
      <form method="post">
        <div style="margin-bottom:10px;">
          <label>Username</label><br>
          <input type="text" name="username" autofocus style="width:100%;padding:6px;">
        </div>
        <div style="margin-bottom:10px;">
          <label>Password</label><br>
          <input type="password" name="password" style="width:100%;padding:6px;">
        </div>
        <button type="submit" style="padding:8px 16px;">Log In</button>
      </form>
      <p style="color:#888;font-size:12px;">Authorized administrators only. All access attempts are logged.</p>
    </body></html>
    """


@app.route("/logout", methods=["POST"])
def logout():
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        auth.revoke_session(token)
    resp = make_response(redirect(url_for("login")))
    resp.delete_cookie(SESSION_COOKIE)
    return resp


# ---------------------------------------------------------------------
# Dashboard log buffer
# ---------------------------------------------------------------------
# A ring buffer with increasing ids. /api/telemetry?since=<id> returns only
# newer entries and never removes any, so two browser tabs no longer steal
# each other's lines (the old queue was drained by whoever polled first).
# "Clear" in the dashboard only clears the browser view; nothing here and
# nothing in logs/auth_audit.log is ever deleted by the UI.

LOG_RING = collections.deque(maxlen=1000)
_log_seq = 0
_log_lock = threading.Lock()


def add_log(level, component, msg):
    global _log_seq
    with _log_lock:
        _log_seq += 1
        LOG_RING.append({
            "id": _log_seq,
            "ts": time.time(),
            "time": time.strftime("%H:%M:%S"),
            "level": level,
            "component": component,
            "msg": str(msg)[:500],
        })


_COMP_RE = re.compile(r"^\[([A-Za-z_ ]{2,20})\]\s*(.*)$")
_ERR_RE = re.compile(
    r"\b(error|failed|failure|crash(?:ed)?|exception|traceback|could not|cannot|unavailable)\b", re.I)
_WARN_RE = re.compile(
    r"(rejected|suppressed|retrying|backing off|disconnected|waiting for|not a command|ignored|missing)", re.I)
_OK_RE = re.compile(
    r"(\bactive\b|\bloaded\b|\bopened\b|receiving frames|welcome|started by|\bok\b|\bstarted\b|\bready\b)", re.I)


def classify_line(line):
    """Turn a line printed by virtual_mouse.py into (level, component, msg)."""
    m = _COMP_RE.match(line)
    if m:
        comp, msg = m.group(1).strip().upper(), m.group(2)
    else:
        comp, msg = "ENGINE", line

    if comp == "ERROR":
        return "ERROR", "ENGINE", msg
    if comp == "WARNING":
        return "WARNING", "ENGINE", msg
    if re.match(r"^(Traceback|[A-Za-z_.]*(Error|Exception)\b)", msg):
        return "ERROR", comp, msg
    if "warning" in msg.lower():
        return "WARNING", comp, msg
    if _ERR_RE.search(msg):
        return "ERROR", comp, msg
    if _WARN_RE.search(msg):
        return "WARNING", comp, msg
    if _OK_RE.search(msg):
        return "SUCCESS", comp, msg
    return "INFO", comp, msg


# ---------------------------------------------------------------------
# Engine (virtual_mouse.py child process) state
# ---------------------------------------------------------------------

CHILD_DEFAULTS = {
    "gesture": "idle",
    "fps": 0,
    "confidence": 0.0,
    "voice": "—",
    "cursor_x": 0,
    "cursor_y": 0,
    "latency_ms": 0.0,
    "latency_capture_ms": 0.0,
    "latency_inference_ms": 0.0,
    "voice_latency_ms": 0.0,
    "dragging": False,
    "asr_engine": "unavailable",
    "gesture_engine": "rule-based",
    "camera_status": "stopped",
    "camera_error": "",
    "hand_detected": False,
    "mic_status": "stopped",
    "vosk_status": "stopped",
    "voice_error": "",
    "mic_level": 0.0,
    "voice_partial": "",
    "voice_seq": 0,
    "voice_command": "",
    "voice_ok": None,
    "voice_mode": "",
    "mic_device": "",
    "voice_unreachable": [],
    "gesture_actions": 0,
    "voice_actions": 0,
    "actions_ok": 0,
    "actions_failed": 0,
}


class VMState:
    """engine_state:
         stopped  - no process
         starting - process spawned, no telemetry from it yet
         running  - process alive and reporting telemetry
         stopping - stop requested, waiting for clean exit
         failed   - process exited without being asked to
    This is derived from the real process (poll()) and from actual output
    of the child, never from the fact that a request was accepted."""

    def __init__(self):
        self.lock = threading.RLock()
        self.process = None
        self.reader = None
        self.watcher = None

        self.engine_state = "stopped"
        self.stop_requested = False
        self.start_time = None
        self.exit_code = None
        self.failure_reason = ""
        self.last_error = ""

        self.child = dict(CHILD_DEFAULTS)
        self.config = {}

        self.levels = collections.deque(maxlen=400)   # (seq, value)
        self.level_seq = 0


state = VMState()
psutil.cpu_percent(interval=None)    # prime: the first call always returns 0.0


def _alive():
    p = state.process
    return p is not None and p.poll() is None


def stream_logs(process):
    """Read output from virtual_mouse.py."""

    try:
        for line in iter(process.stdout.readline, ''):

            if not line:
                break

            log_msg = line.strip()

            if not log_msg:
                continue

            # -------------------------------
            # TELEMETRY FROM VIRTUAL MOUSE
            # -------------------------------
            if log_msg.startswith("TELEMETRY:"):

                try:
                    data = json.loads(log_msg[len("TELEMETRY:"):])
                except json.JSONDecodeError as e:
                    logger.error(f"Telemetry JSON error: {e}")
                    continue

                if not isinstance(data, dict):
                    continue

                levels = data.pop("mic_levels", None)

                with state.lock:
                    if state.process is process:
                        state.child.update(data)
                        if state.engine_state == "starting":
                            state.engine_state = "running"
                        if isinstance(levels, list):
                            for v in levels:
                                if isinstance(v, (int, float)):
                                    state.level_seq += 1
                                    state.levels.append((state.level_seq, float(v)))
                continue

            if log_msg.startswith("CONFIG:"):
                try:
                    cfg = json.loads(log_msg[len("CONFIG:"):])
                    if isinstance(cfg, dict):
                        with state.lock:
                            state.config = cfg
                except json.JSONDecodeError:
                    pass
                continue

            # -------------------------------
            # NORMAL LOG
            # -------------------------------
            level, comp, msg = classify_line(log_msg)
            if level == "ERROR":
                with state.lock:
                    state.last_error = msg
            add_log(level, comp, msg)

    except Exception as e:
        logger.error(f"Log streaming error: {e}")


def _watch(process, reader):
    """Wait for the child to exit and record how it ended."""

    rc = process.wait()
    reader.join(timeout=2)

    try:
        if process.stdin:
            process.stdin.close()
    except Exception:
        pass

    with state.lock:
        if state.process is not process:
            return

        state.exit_code = rc

        if state.stop_requested:
            state.engine_state = "stopped"
            state.failure_reason = ""
            add_log("INFO", "DASHBOARD", f"Engine stopped (exit code {rc}).")
        else:
            state.engine_state = "failed"
            state.failure_reason = (
                state.last_error
                or f"The engine exited unexpectedly (exit code {rc})."
            )
            add_log("ERROR", "DASHBOARD",
                    f"Engine exited unexpectedly (exit code {rc}): {state.failure_reason}")

        state.child.update({
            "fps": 0, "gesture": "idle", "hand_detected": False,
            "dragging": False, "mic_level": 0.0, "voice_partial": "",
        })
        state.process = None
        state.start_time = None
        logger.info(f"Virtual mouse exited with code {rc}.")


@app.route("/")
@login_required
def index():
    return render_template("index.html")


def _mjpeg_generator():
    """Poll the JPEG frame virtual_mouse.py writes to disk and re-emit it
    as a multipart stream. Simple, robust across the subprocess boundary.
    The stream ends shortly after the engine stops (it used to loop
    forever and could show a stale frame from the previous run)."""

    boundary = b"--frame"
    last_mtime = None
    idle_since = None

    while True:

        if state.engine_state in ("starting", "running", "stopping"):
            idle_since = None
        else:
            idle_since = idle_since or time.time()
            if time.time() - idle_since > 1.5:
                return

        frame_bytes = None

        try:
            if os.path.exists(LIVE_FRAME_PATH):

                mtime = os.path.getmtime(LIVE_FRAME_PATH)

                if mtime != last_mtime:
                    with open(LIVE_FRAME_PATH, "rb") as f:
                        frame_bytes = f.read()
                    last_mtime = mtime

        except Exception:
            frame_bytes = None

        if frame_bytes:
            yield (
                boundary + b"\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(frame_bytes)).encode() + b"\r\n\r\n"
                + frame_bytes + b"\r\n"
            )

        time.sleep(1.0 / 15.0)


@app.route("/video_feed")
@login_required
def video_feed():
    return Response(
        _mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
    )


def _state_payload(**extra):
    with state.lock:
        payload = {
            "engine_state": state.engine_state,
            "failure_reason": state.failure_reason,
        }
    payload.update(extra)
    return payload


@app.route("/api/start", methods=["POST"])
@login_required
def start_vm():

    with state.lock:

        # Prevent duplicate process. The check and the spawn happen under
        # one lock and the state flips to "starting" before the lock is
        # released, so a double click or a second tab can never start a
        # second engine (and a second camera/microphone stream).
        if _alive():
            return jsonify(_state_payload(
                success=False,
                reason=("already running" if state.engine_state == "running"
                        else f"engine is {state.engine_state}")
            ))

        if not os.path.exists(VM_SCRIPT):
            return jsonify(_state_payload(
                success=False,
                reason="virtual_mouse.py not found"
            ))

        # Fresh run: forget the previous run's result and any stale frame.
        state.child = dict(CHILD_DEFAULTS)
        state.child.update({"camera_status": "initializing",
                            "mic_status": "checking", "vosk_status": "loading"})
        state.config = {}
        state.exit_code = None
        state.failure_reason = ""
        state.last_error = ""
        state.stop_requested = False
        try:
            os.remove(LIVE_FRAME_PATH)
        except OSError:
            pass

        # The dashboard has already authenticated this admin. The child is a
        # separate process and cannot see our session, so it receives a
        # random single-launch token instead of a console password prompt
        # (that prompt could never be answered in a background process).
        # stdin is a pipe: "STOP" asks for a clean shutdown and end-of-file
        # tells the child that Flask has gone away.
        env = {
            **os.environ,
            "HEADLESS": "1",
            "VM_DASHBOARD_LAUNCH_TOKEN": secrets.token_urlsafe(32),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
        }

        logger.info(f"Engine start requested by admin '{request.admin_username}'")

        try:
            proc = subprocess.Popen(
                [sys.executable, "-u", VM_SCRIPT],
                cwd=BASE_DIR,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env
            )
        except Exception as e:
            state.engine_state = "failed"
            state.failure_reason = f"Could not start the engine process: {e}"
            add_log("ERROR", "DASHBOARD", state.failure_reason)
            return jsonify(_state_payload(success=False, reason=state.failure_reason))

        state.process = proc
        state.engine_state = "starting"
        state.start_time = time.time()
        add_log("INFO", "DASHBOARD",
                f"Engine start requested by '{request.admin_username}'; process started.")

        state.reader = threading.Thread(target=stream_logs, args=(proc,), daemon=True)
        state.reader.start()
        state.watcher = threading.Thread(target=_watch, args=(proc, state.reader), daemon=True)
        state.watcher.start()

    # Verify the child really survived start-up (import errors, immediate
    # crashes) instead of reporting success just because Popen returned.
    deadline = time.time() + 1.2
    while time.time() < deadline and proc.poll() is None:
        time.sleep(0.05)

    if proc.poll() is not None:
        state.watcher.join(timeout=2)
        return jsonify(_state_payload(
            success=False,
            reason=state.failure_reason or "The engine exited immediately."
        ))

    return jsonify(_state_payload(success=True))


@app.route("/api/stop", methods=["POST"])
@login_required
def stop_vm():

    with state.lock:
        process = state.process
        watcher = state.watcher

        if process is None or process.poll() is not None:
            return jsonify(_state_payload(success=False, reason="not running"))

        state.stop_requested = True
        state.engine_state = "stopping"

    add_log("INFO", "DASHBOARD", f"Engine stop requested by '{request.admin_username}'.")

    try:
        # Ask for a clean shutdown first: it releases a held mouse button,
        # the camera and the microphone. On Windows terminate() is a hard
        # kill that skips all of that.
        try:
            process.stdin.write("STOP\n")
            process.stdin.flush()
        except Exception:
            pass

        try:
            process.wait(timeout=8)

        except subprocess.TimeoutExpired:

            add_log("WARNING", "DASHBOARD", "Engine did not stop in time; terminating.")
            logger.warning("Process did not stop cleanly. Terminating...")

            process.terminate()

            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)

        if watcher is not None:
            watcher.join(timeout=3)

        return jsonify(_state_payload(success=True))

    except Exception as e:

        logger.error(f"Stop error: {e}")

        return jsonify(_state_payload(success=False, reason=str(e)))


@app.route("/api/telemetry")
@login_required
def get_telemetry():
    """Telemetry + status snapshot.

    Query parameters (optional, so the route and its existing response
    fields are unchanged):
      since=<log id>   only log lines newer than this id
      lvl=<level seq>  only microphone-level samples newer than this
    """

    since = request.args.get("since", default=0, type=int) or 0
    lvl = request.args.get("lvl", default=None, type=int)

    cpu = psutil.cpu_percent(interval=None)
    ram = psutil.virtual_memory().percent

    with state.lock:
        child = dict(state.child)
        config = dict(state.config)
        engine_state = state.engine_state
        failure_reason = state.failure_reason
        exit_code = state.exit_code
        alive = _alive()
        uptime = round(time.time() - state.start_time) if state.start_time else 0
        if lvl is None:
            levels = [v for _, v in list(state.levels)[-30:]]
        else:
            levels = [v for s, v in state.levels if s > lvl]
        lvl_cursor = state.level_seq

    with _log_lock:
        if since <= 0:
            logs = list(LOG_RING)[-200:]
        else:
            logs = [e for e in LOG_RING if e["id"] > since]
        log_cursor = _log_seq

    payload = dict(child)
    payload.update({

        "status": "Active" if alive else "Idle",
        "engine_state": engine_state,
        "process_alive": alive,
        "exit_code": exit_code,
        "failure_reason": failure_reason,

        "cpu": f"{cpu:.1f}%",
        "ram": f"{ram:.1f}%",
        "cpu_percent": cpu,
        "ram_percent": ram,

        "uptime": uptime,

        "config": config,
        "session_user": request.admin_username,
        "server_time": time.time(),

        "logs": logs,
        "log_cursor": log_cursor,
        "mic_levels": levels,
        "lvl_cursor": lvl_cursor,
    })

    return jsonify(payload)


def _stop_engine_at_exit():
    """If Flask exits (Ctrl+C), ask the child to release the mouse, camera
    and microphone. (If this never runs, the child still stops by itself
    when its stdin reaches end-of-file.)"""
    p = state.process
    if p is not None and p.poll() is None:
        state.stop_requested = True
        try:
            p.stdin.write("STOP\n")
            p.stdin.flush()
            p.wait(timeout=6)
        except Exception:
            try:
                p.terminate()
            except Exception:
                pass


atexit.register(_stop_engine_at_exit)


if __name__ == "__main__":

    host = os.environ.get("VM_HOST", "0.0.0.0")
    port = int(os.environ.get("VM_PORT", "5000"))

    if host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning(
            "Dashboard is listening on %s over plain HTTP: anyone on your network can "
            "reach the login page. Set VM_HOST=127.0.0.1 to allow only this computer.",
            host
        )

    app.run(
        host=host,
        port=port,
        debug=False,          # no reloader: it would start the app (and the engine) twice
        use_reloader=False,
        threaded=True
    )
