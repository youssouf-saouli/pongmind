"""Small always-on-top window showing runs/status.json (running / paused because... / progress / ETA / safe to shut down)."""
import json, os, subprocess, sys, time, tkinter as tk
from tkinter import messagebox, ttk
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "status.json")
root = tk.Tk(); root.title("PongMind training"); root.attributes("-topmost", True); root.geometry("400x215")
lab = tk.Label(root, font=("Consolas", 11), justify="left", anchor="w"); lab.pack(fill="x", padx=10, pady=(10, 4))
bar = ttk.Progressbar(root, length=350, maximum=100); bar.pack(padx=10)
safe = tk.Label(root, font=("Consolas", 11, "bold"), fg="#0a0"); safe.pack(fill="x", padx=10, pady=6)
stop_at = None; shutdown = False
def ask_stop(off):
    global stop_at, shutdown
    if off and not messagebox.askokcancel("Shut down the PC", "Save the training, then shut down the PC?\nSave your own documents first."): return
    open(os.path.join(os.path.dirname(path), "STOP"), "w").close(); stop_at, shutdown = time.time(), off
btns = tk.Frame(root); btns.pack(pady=(0, 8))
tk.Button(btns, text="Save + stop", command=lambda: ask_stop(False)).pack(side="left", padx=5)
tk.Button(btns, text="Save + shut down PC", command=lambda: ask_stop(True)).pack(side="left", padx=5)
def check_stop():
    """True once the trainer confirms its save (or after 3 min: the last automatic save is used)."""
    global stop_at
    if stop_at is None: return
    try: state = json.load(open(path))["state"]
    except Exception: state = ""
    if state in ("stopped", "finished") or time.time() - stop_at > 180:
        stop_at = None
        if shutdown: subprocess.Popen(["shutdown", "/s", "/t", "20", "/c", "Training saved. Shutting down (cancel: shutdown /a)"])
def refresh():
    check_stop()
    try:
        s = json.load(open(path))
        lab.config(text=f"{s['state'].upper()} {s['reason']}\n{s['step']:,} / {s['total']:,} steps ({s['percent']}%)\n"
                        f"ETA {s['eta_hours']} h   {s['steps_per_s']} steps/s\nupdated {s['updated']}")
        bar["value"] = s["percent"]
        if stop_at: safe.config(text="Saving, please wait...")
        else: safe.config(text="Safe to shut down: YES (resumes automatically)" if s["state"] != "finished" else "Finished!")
    except Exception:
        lab.config(text="Waiting for the training to start...")
    root.after(3000, refresh)
refresh(); root.mainloop()
