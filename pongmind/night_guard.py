"""
night_guard.py - keep long trainings polite on a personal PC (same design as the Rocket League bots).
- Runs at lowest CPU priority, pauses while the PC is busy: other programs using the CPU/RAM,
  a game (Rocket League...) running, or the laptop on battery.
- Only ONE training at a time on the PC: a lock file in %USERPROFILE%\\Projects\\.training.lock
  (the Rocket League training uses the same lock).
- Writes runs/status.json + runs/STATUS.txt (state, reason, progress, ETA, safe to shut down),
  shown live by status_window.py, plus Windows notifications on pause/resume/end.
- Training scripts call guard.tick(step) in their loop and guard.checkpointed(step) after saving.
"""
import json, os, subprocess, sys, time, atexit
try:
    import psutil
except ImportError:
    psutil = None

BUSY_APPS = {"rocketleague.exe", "obs64.exe", "afterfx.exe", "adobe premiere pro.exe", "blender.exe"}
LOCK = os.path.join(os.path.expanduser("~"), "Projects", ".training.lock")

def notify(title, text):
    """Windows balloon notification (no extra package). Silent no-op elsewhere."""
    if os.name != "nt": return
    ps = ("Add-Type -AssemblyName System.Windows.Forms;$n=New-Object System.Windows.Forms.NotifyIcon;"
          "$n.Icon=[System.Drawing.SystemIcons]::Information;$n.Visible=$true;"
          f"$n.ShowBalloonTip(8000,'{title.replace(chr(39), '')}','{text.replace(chr(39), '')}',0);Start-Sleep 9;$n.Dispose()")
    try: subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps],
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception: pass

def safe_replace(tmp, dst, tries=50):
    """os.replace that waits while another program (status window, antivirus) briefly holds the file on Windows."""
    for i in range(tries):
        try: os.replace(tmp, dst); return True
        except PermissionError: time.sleep(0.1)
    return False

class LockBusy(RuntimeError): pass

def acquire_lock(name):
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    if os.path.exists(LOCK):
        try:
            info = json.load(open(LOCK)); pid = info.get("pid")
            if psutil and pid and pid != os.getpid() and psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower():
                raise LockBusy(f"another training is running: {info.get('name')} (pid {pid})")
        except (ValueError, OSError, AttributeError, psutil.Error): pass
    with open(LOCK, "w") as f:
        json.dump({"name": name, "pid": os.getpid(), "since": time.strftime("%Y-%m-%d %H:%M")}, f)
    atexit.register(release_lock)

def release_lock():
    try:
        with open(LOCK) as f: mine = json.load(f).get("pid") == os.getpid()
        if mine: os.remove(LOCK)
    except (OSError, ValueError, AttributeError): pass

class NightGuard:
    def __init__(self, name, total_steps, status_dir="runs", busy_cpu=50.0, min_free_gb=0.6, check_every=2000):
        self.name, self.total, self.dir = name, total_steps, status_dir
        self.busy_cpu, self.min_free, self.every = busy_cpu, min_free_gb, check_every
        self.t0, self.step0, self.last_ckpt, self.paused_s, self.paused = time.time(), None, None, 0.0, False
        os.makedirs(status_dir, exist_ok=True)
        self.stop_file = os.path.join(status_dir, "STOP")
        if os.path.exists(self.stop_file): os.remove(self.stop_file)
        while True:
            try: acquire_lock(name); break
            except LockBusy as e:
                self.write(0, "waiting", f"({e})")
                if os.path.exists(self.stop_file): self.write(0, "stopped", ""); sys.exit(0)
                time.sleep(5)
        self.t0, self.step0 = time.time(), None
        if psutil:
            try: psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
            except Exception: pass
        notify(name, "Training started (low priority, pauses when you use the PC).")

    def _busy(self):
        if psutil is None: return None
        b = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
        if b is not None and not b.power_plugged: return "laptop on battery"
        names = {(p.info["name"] or "").lower() for p in psutil.process_iter(["name"])}
        hit = names & BUSY_APPS
        if hit: return "running " + ", ".join(sorted(hit))
        mine = sum(c.cpu_percent(None) for c in [psutil.Process()] + psutil.Process().children(recursive=True))
        total = psutil.cpu_percent(interval=2.0)
        other = total - mine / max(1, psutil.cpu_count())
        if other > self.busy_cpu: return f"you are using the PC ({other:.0f}% CPU)"
        free = psutil.virtual_memory().available / 2**30
        if free < self.min_free: return f"only {free:.1f} GB of memory free"
        return None

    def write(self, step, state="running", reason=""):
        if self.step0 is None: self.step0 = step
        el = time.time() - self.t0 - self.paused_s
        rate = (step - self.step0) / el if el > 5 else 0
        eta = (self.total - step) / rate / 3600 if rate > 0 else None
        lost = None if self.last_ckpt is None else step - self.last_ckpt
        s = {"project": self.name, "state": state, "reason": reason, "step": step, "total": self.total,
             "percent": round(100 * step / self.total, 2), "steps_per_s": round(rate, 1),
             "eta_hours": None if eta is None else round(eta, 1), "last_checkpoint_step": self.last_ckpt,
             "safe_to_shut_down": True, "steps_lost_if_shut_down_now": lost, "pid": os.getpid(),
             "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        tmp = os.path.join(self.dir, "status.json.tmp")
        with open(tmp, "w") as f: json.dump(s, f, indent=1)
        safe_replace(tmp, os.path.join(self.dir, "status.json"), tries=5)
        try: txt = open(os.path.join(self.dir, "STATUS.txt"), "w", encoding="utf-8")
        except PermissionError: return s                  # someone is reading it: next update will do
        with txt as f:
            f.write(f"{self.name}: {state.upper()} {reason}\nProgress {s['percent']}% ({step}/{self.total})\n"
                    f"ETA {s['eta_hours']} h | {s['steps_per_s']} steps/s\n"
                    f"Safe to shut down: YES - resumes from checkpoint step {self.last_ckpt}\n")
        return s

    def tick(self, step):
        """Returns True when the user asked to save and stop (button in status_window.py)."""
        if step % 50 == 0 and os.path.exists(self.stop_file): return True
        if step % self.every: return False
        reason = self._busy()
        if reason and not self.paused:
            self.paused = True; notify(self.name, f"Paused: {reason}. Resumes by itself.")
        while reason:
            self.write(step, "paused", "because " + reason); print(f"[guard] paused: {reason}", flush=True)
            t = time.time()
            while time.time() - t < 30:
                if os.path.exists(self.stop_file): return True
                time.sleep(1)
            self.paused_s += time.time() - t
            reason = self._busy()
        if self.paused:
            self.paused = False; notify(self.name, "Resumed training.")
        self.write(step)
        return False

    def checkpointed(self, step):
        self.last_ckpt = step; self.write(step, "running", "(checkpoint saved)")

    def stopped(self, step):
        self.write(step, "stopped", "(progress saved)"); release_lock()

    def finish(self, msg):
        self.write(self.total, "finished", msg); notify(self.name, msg)
