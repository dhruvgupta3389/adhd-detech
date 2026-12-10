"""SCBOS operator menu (Tkinter). Run on the Pi:  python app.py"""
import hashlib
import json
import queue
import re
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import config as C

HERE = Path(__file__).resolve().parent
STIMULI = HERE / "stimuli"
SESSIONS = HERE / "sessions"
DONE = object()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_meta(out, **extra):
    p = out / "meta.json"
    meta = json.loads(p.read_text()) if p.exists() else {}
    meta.update(extra)
    p.write_text(json.dumps(meta, indent=2, default=str))


class App:
    def __init__(self, root):
        self.root, self.q = root, queue.Queue()
        root.title("SCBOS - behavioural observation (not a diagnostic tool)")
        f = ttk.Frame(root, padding=12)
        f.grid(sticky="nsew")
        ttk.Label(f, text="Child ID (code only, e.g. C001 - no names):").grid(row=0, column=0, sticky="w")
        self.cid = ttk.Entry(f, width=16)
        self.cid.grid(row=0, column=1, sticky="w")
        ttk.Label(f, text="Stimulus video:").grid(row=1, column=0, sticky="w")
        vids = sorted(p.name for p in STIMULI.glob("*.mp4") if p.name != "calibration.mp4")
        self.stim = ttk.Combobox(f, values=vids, state="readonly", width=40)
        self.stim.grid(row=1, column=1, sticky="w")
        if vids:
            self.stim.current(0)
        self.keep = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Keep raw video (parental consent given for video storage)",
                        variable=self.keep).grid(row=2, column=0, columnspan=2, sticky="w", pady=4)
        self.btn_start = ttk.Button(f, text="Start session", command=self.start)
        self.btn_start.grid(row=3, column=0, sticky="w", pady=6)
        self.btn_export = ttk.Button(f, text="Export to USB (encrypted)...", command=self.export_window)
        self.btn_export.grid(row=3, column=1, sticky="w")
        ttk.Label(f, text="During playback: keys 1-9 mark events, p/space pause, q stop.\n"
                          + ", ".join(f"{k}={v}" for k, v in list(C.KEY_LABELS.items())[:5])).grid(
            row=4, column=0, columnspan=2, sticky="w")
        self.logbox = tk.Text(f, width=80, height=14, state="disabled")
        self.logbox.grid(row=5, column=0, columnspan=2, pady=6)
        root.after(200, self.poll)

    # thread-safe logging: workers only touch the queue, the Tk thread drains it
    def log(self, msg):
        self.q.put(msg)

    def poll(self):
        while not self.q.empty():
            msg = self.q.get()
            if msg is DONE:
                self.btn_start.config(state="normal")
                self.btn_export.config(state="normal")
                continue
            self.logbox.config(state="normal")
            self.logbox.insert("end", f"{datetime.now():%H:%M:%S}  {msg}\n")
            self.logbox.see("end")
            self.logbox.config(state="disabled")
        self.root.after(200, self.poll)

    def start(self):
        cid = self.cid.get().strip().upper()
        if not re.fullmatch(C.CHILD_ID_PATTERN, cid):
            messagebox.showerror("Child ID", "Use a coded ID like C001 (letters then digits). Never a name.")
            return
        if not self.stim.get():
            messagebox.showerror("Stimulus", f"No videos found in {STIMULI}")
            return
        stim = STIMULI / self.stim.get()
        if not stim.with_suffix(".events.csv").exists() and not messagebox.askyesno(
                "No events file", f"{stim.with_suffix('.events.csv').name} not found.\n"
                "Segments and instructions will not be scored. Continue?"):
            return
        out = SESSIONS / f"{cid}_{datetime.now():%Y%m%d-%H%M}"
        if out.exists():
            out = out.with_name(out.name + f"{datetime.now():%S}")
        out.mkdir(parents=True)
        write_meta(out, child_id=cid, date=datetime.now().isoformat(timespec="seconds"), stimulus=stim.name,
                   keep_video=self.keep.get(), version=C.VERSION,
                   config={k: getattr(C, k) for k in dir(C) if k.isupper()},
                   models={p.name: sha256(p) for p in (HERE / "models").glob("*.task")})
        self.btn_start.config(state="disabled")
        self.btn_export.config(state="disabled")
        threading.Thread(target=self.work, args=(out, stim, self.keep.get()), daemon=True).start()

    def work(self, out, stim, keep):
        try:
            import analyse
            import report
            import session
            self.log(f"session folder: {out}")
            info = session.run_session(out, stim, self.log)
            write_meta(out, session=info)
            if not info["completed"]:
                self.log("WARNING: stimulus did not start (stopped during calibration)")
            self.log("analysing... (the screen can be turned away from the child now)")
            analyse.analyse(out, progress=self.log)
            report.report(out, progress=self.log)
            if not keep:
                for v in (out / "video.avi", out / "video.mp4"):
                    v.unlink(missing_ok=True)
                self.log("raw video deleted (no video consent)")
            write_meta(out, video_kept=keep)
            self.log(f"DONE - report: {out / 'report.pdf'}")
        except Exception as e:  # keep whatever was recorded; video is NOT deleted on failure
            self.log(f"ERROR: {e}  (data kept in {out})")
        finally:
            self.q.put(DONE)

    def export_window(self):
        w = tk.Toplevel(self.root)
        w.title("Encrypted export")
        sessions = sorted(p for p in SESSIONS.glob("*") if p.is_dir()) if SESSIONS.exists() else []
        ttk.Label(w, text="Sessions (select one or more):").grid(row=0, column=0, sticky="w", padx=8)
        lb = tk.Listbox(w, selectmode="extended", width=40, height=10)
        for s in sessions:
            lb.insert("end", s.name)
        lb.grid(row=1, column=0, columnspan=2, padx=8)
        dest = tk.StringVar(value="/media")
        ttk.Button(w, text="Choose USB folder...",
                   command=lambda: dest.set(filedialog.askdirectory(initialdir=dest.get()) or dest.get())
                   ).grid(row=2, column=0, sticky="w", padx=8)
        ttk.Label(w, textvariable=dest).grid(row=2, column=1, sticky="w")
        ttk.Label(w, text="Password (min 10 chars):").grid(row=3, column=0, sticky="w", padx=8)
        pw1 = ttk.Entry(w, show="*")
        pw1.grid(row=3, column=1)
        ttk.Label(w, text="Repeat password:").grid(row=4, column=0, sticky="w", padx=8)
        pw2 = ttk.Entry(w, show="*")
        pw2.grid(row=4, column=1)
        delete = tk.BooleanVar(value=False)
        ttk.Checkbutton(w, text="Delete these sessions from the Pi after the archive is verified",
                        variable=delete).grid(row=5, column=0, columnspan=2, sticky="w", padx=8)

        def go():
            chosen = [sessions[i] for i in lb.curselection()]
            if not chosen:
                messagebox.showerror("Export", "Select at least one session.", parent=w)
                return
            if pw1.get() != pw2.get():
                messagebox.showerror("Export", "Passwords differ.", parent=w)
                return
            if delete.get() and not messagebox.askyesno(
                    "Confirm permanent deletion",
                    f"After the archive is verified, {len(chosen)} session folder(s) will be PERMANENTLY "
                    "deleted from this Pi. This cannot be undone. Continue?", parent=w):
                return
            password, dst, dele = pw1.get(), dest.get(), delete.get()
            w.destroy()

            def run():
                try:
                    import export
                    self.log(f"exported: {export.export(chosen, dst, password, dele)}"
                             + ("  (Pi copies deleted)" if dele else ""))
                except Exception as e:
                    self.log(f"EXPORT ERROR: {e}")
                finally:
                    self.q.put(DONE)
            self.btn_start.config(state="disabled")
            self.btn_export.config(state="disabled")
            threading.Thread(target=run, daemon=True).start()

        ttk.Button(w, text="Export", command=go).grid(row=6, column=0, pady=8, padx=8, sticky="w")


if __name__ == "__main__":
    STIMULI.mkdir(exist_ok=True)
    SESSIONS.mkdir(exist_ok=True)
    root = tk.Tk()
    App(root)
    root.mainloop()
