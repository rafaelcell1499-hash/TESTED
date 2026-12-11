"""RVC Trainer GUI - CPU-first training front-end for RVC (tuned for RX 6650 XT + i5-12th Gen, Windows 11).

Wraps the stock RVC WebUI scripts (preprocess -> f0 -> features -> train.py) in a simple GUI.
Run:  python main.py
"""
import os, sys, re, shutil, queue, platform, subprocess, threading, time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
FALLBACK_MSG = ("GPU training is not stable on your current setup. Switching to CPU mode for reliability. "
                "Training will be slower but will complete successfully.")
ERR_PAT = re.compile(r"MemoryError|out of memory|CUDA|cuda|Traceback|RuntimeError|torch_directml|Error", re.I)
HINTS = [
    (re.compile(r"MemoryError|out of memory", re.I),
     "Out of memory: lower the batch size (try 2-4) or close other programs."),
    (re.compile(r"CUDA|cuda"),
     "CUDA message detected. AMD GPUs do not use CUDA - you probably installed the NVIDIA requirements. Use CPU mode."),
    (re.compile(r"torch_directml"),
     "torch_directml problem. Run: pip install -r requirements-dml.txt  - or simply use CPU mode."),
    (re.compile(r"ffmpeg", re.I),
     "ffmpeg problem. Install ffmpeg and add it to your system PATH, then restart this app."),
]


def ps(cmd):
    """Run a PowerShell one-liner (Windows) and return stdout text."""
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True,
                           text=True, timeout=20, creationflags=NOWIN, stdin=subprocess.DEVNULL)
        return r.stdout.strip()
    except Exception:
        return ""


def detect_hardware(py):
    info = {"os": platform.system(), "cpu": platform.processor() or "Unknown CPU",
            "threads": os.cpu_count() or 4, "gpus": [], "dml": False, "dml_msg": ""}
    if info["os"] == "Windows":
        info["cpu"] = ps("(Get-CimInstance Win32_Processor).Name") or info["cpu"]
        info["gpus"] = [g for g in ps("(Get-CimInstance Win32_VideoController).Name").splitlines() if g.strip()]
    info["amd_6650xt"] = any("6650" in g for g in info["gpus"])
    info["intel12"] = bool(re.search(r"12th Gen|i[3579]-12", info["cpu"]))
    try:
        if not py or not Path(py).exists():
            raise RuntimeError("Set the RVC Python path in the Setup tab to test DirectML")
        r = subprocess.run([py, "-c", "import torch_directml as d;print(d.device_count())"],
                           capture_output=True, text=True, timeout=90, creationflags=NOWIN,
                           stdin=subprocess.DEVNULL)
        if r.returncode == 0 and r.stdout.strip().isdigit() and int(r.stdout.strip()) > 0:
            info["dml"] = True
        else:
            info["dml_msg"] = (r.stderr.strip().splitlines() or ["torch_directml not available"])[-1]
    except Exception as e:
        info["dml_msg"] = str(e)
    info["rec_threads"] = min(info["threads"], 12)
    return info


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        self.title("RVC Trainer (CPU-first, AMD-aware)")
        self.geometry("1000x720")
        self.q = queue.Queue()
        self.proc = None
        self.stop_flag = False
        self.hw = None
        self.total_epochs = 1
        self.steps, self.lgen, self.lmel = [], [], []
        self.hinted = set()
        self.cores = os.cpu_count() or 4
        self.v = {k: tk.StringVar(value=val) for k, val in dict(
            rvc="", py="" if getattr(sys, "frozen", False) else sys.executable, data="", name="my_voice", sr="40k", f0="rmvpe",
            device="CPU").items()}
        self.v["slice"] = tk.DoubleVar(value=3.7)
        self.v["pre_t"] = tk.IntVar(value=min(self.cores, 12))
        self.v["train_t"] = tk.IntVar(value=min(self.cores, 12))
        self.v["bs"] = tk.IntVar(value=4)
        self.v["epochs"] = tk.StringVar(value="300")
        self.v["save"] = tk.StringVar(value="50")
        self.v["skip_pre"] = tk.BooleanVar(value=False)
        tabs = ctk.CTkTabview(self)
        tabs.pack(fill="both", expand=True, padx=8, pady=8)
        self.tabs = tabs
        for t in ("Setup", "Dataset", "Training", "Monitor", "Models"):
            tabs.add(t)
        self.build_setup(tabs.tab("Setup"))
        self.build_dataset(tabs.tab("Dataset"))
        self.build_training(tabs.tab("Training"))
        self.build_monitor(tabs.tab("Monitor"))
        self.build_models(tabs.tab("Models"))
        self.after(100, self.poll)
        self.refresh_hw()

    # ---------- UI helpers ----------
    def row(self, parent, label, widget_fn):
        f = ctk.CTkFrame(parent, fg_color="transparent")
        f.pack(fill="x", pady=4, padx=6)
        ctk.CTkLabel(f, text=label, width=210, anchor="w").pack(side="left")
        widget_fn(f)
        return f

    def path_row(self, parent, label, key, folder=True):
        def mk(f):
            ctk.CTkEntry(f, textvariable=self.v[key]).pack(side="left", fill="x", expand=True, padx=4)
            cmd = (lambda: self.v[key].set(filedialog.askdirectory() or self.v[key].get())) if folder else \
                  (lambda: self.v[key].set(filedialog.askopenfilename() or self.v[key].get()))
            ctk.CTkButton(f, text="Browse", width=80, command=cmd).pack(side="left")
        self.row(parent, label, mk)

    def slider_row(self, parent, label, key, lo, hi, steps=None):
        def mk(f):
            lab = ctk.CTkLabel(f, text=str(self.v[key].get()), width=50)
            s = ctk.CTkSlider(f, from_=lo, to=hi, number_of_steps=steps or (hi - lo),
                              command=lambda x: (self.v[key].set(round(x, 1) if steps else int(x)),
                                                 lab.configure(text=str(self.v[key].get()))))
            s.set(self.v[key].get())
            s.pack(side="left", fill="x", expand=True, padx=4)
            lab.pack(side="left")
        self.row(parent, label, mk)

    # ---------- Tabs ----------
    def build_setup(self, p):
        self.path_row(p, "RVC folder (contains infer-web.py)", "rvc")
        self.path_row(p, "Python used by RVC", "py", folder=False)
        self.hw_box = ctk.CTkTextbox(p, height=240)
        self.hw_box.pack(fill="both", expand=True, padx=6, pady=8)
        ctk.CTkButton(p, text="Detect hardware", command=self.refresh_hw).pack(pady=4)

    def build_dataset(self, p):
        self.path_row(p, "Dataset folder (audio files)", "data")
        self.row(p, "Model name", lambda f: ctk.CTkEntry(f, textvariable=self.v["name"]).pack(side="left", fill="x", expand=True, padx=4))
        self.row(p, "Sample rate", lambda f: ctk.CTkOptionMenu(f, variable=self.v["sr"], values=["32k", "40k", "48k"]).pack(side="left", padx=4))
        self.slider_row(p, "Slice length (seconds)", "slice", 2.0, 10.0, steps=16)
        self.slider_row(p, "CPU threads for preprocessing", "pre_t", 1, self.cores)
        self.row(p, "Pitch extractor", lambda f: ctk.CTkOptionMenu(f, variable=self.v["f0"], values=["rmvpe", "harvest", "pm"]).pack(side="left", padx=4))
        self.row(p, "", lambda f: ctk.CTkCheckBox(f, text="Skip preprocessing/extraction (already done)", variable=self.v["skip_pre"]).pack(side="left"))
        ctk.CTkLabel(p, text="Note: RVC's slicer uses a fixed overlap; only slice length is configurable.",
                     text_color="gray").pack(anchor="w", padx=10)

    def build_training(self, p):
        self.row(p, "Device", lambda f: ctk.CTkOptionMenu(f, variable=self.v["device"], values=["CPU", "DirectML (AMD)"],
                                                          command=self.on_device).pack(side="left", padx=4))
        self.dev_warn = ctk.CTkLabel(p, text="CPU mode: stable and recommended.", text_color="#6fcf97", wraplength=850, justify="left")
        self.dev_warn.pack(anchor="w", padx=10)
        self.slider_row(p, "Batch size (4-8 for CPU, 16GB+ RAM)", "bs", 1, 16)
        self.row(p, "Epochs (200-500 typical)", lambda f: ctk.CTkEntry(f, textvariable=self.v["epochs"], width=100).pack(side="left", padx=4))
        self.row(p, "Save every N epochs", lambda f: ctk.CTkEntry(f, textvariable=self.v["save"], width=100).pack(side="left", padx=4))
        self.slider_row(p, "CPU threads for training", "train_t", 1, self.cores)
        self.active_lbl = ctk.CTkLabel(p, text="Active compute device: (press Start)", font=ctk.CTkFont(size=15, weight="bold"))
        self.active_lbl.pack(pady=10)
        bf = ctk.CTkFrame(p, fg_color="transparent")
        bf.pack()
        ctk.CTkButton(bf, text="Start Training", command=self.start).pack(side="left", padx=6)
        ctk.CTkButton(bf, text="Stop", fg_color="#a33", command=self.stop).pack(side="left", padx=6)

    def build_monitor(self, p):
        self.fig = Figure(figsize=(6, 2.6), dpi=90, facecolor="#2b2b2b")
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=p)
        self.canvas.get_tk_widget().pack(fill="x", padx=6, pady=4)
        self.style_ax()
        self.prog = ctk.CTkProgressBar(p)
        self.prog.set(0)
        self.prog.pack(fill="x", padx=10, pady=2)
        self.prog_lbl = ctk.CTkLabel(p, text="Idle")
        self.prog_lbl.pack()
        self.log = ctk.CTkTextbox(p, font=("Consolas", 11))
        self.log.pack(fill="both", expand=True, padx=6, pady=4)
        self.log.tag_config("err", foreground="#ff5555")
        self.log.tag_config("hint", foreground="#f2c94c")
        self.log.tag_config("info", foreground="#6fcf97")

    def build_models(self, p):
        self.lb = tk.Listbox(p, bg="#2b2b2b", fg="white", selectbackground="#1f6aa5", font=("Consolas", 11), borderwidth=0)
        self.lb.pack(fill="both", expand=True, padx=6, pady=6)
        bf = ctk.CTkFrame(p, fg_color="transparent")
        bf.pack(pady=4)
        ctk.CTkButton(bf, text="Refresh", command=self.refresh_models).pack(side="left", padx=4)
        ctk.CTkButton(bf, text="Open model folder", command=self.open_models).pack(side="left", padx=4)
        ctk.CTkButton(bf, text="Start inference (RVC WebUI)", command=self.start_infer).pack(side="left", padx=4)
        self.models = []

    # ---------- Hardware ----------
    def refresh_hw(self):
        self.hw_box.delete("1.0", "end")
        self.hw_box.insert("end", "Detecting hardware...\n")
        threading.Thread(target=lambda: self.q.put(("hw", detect_hardware(self.v["py"].get()))), daemon=True).start()

    def show_hw(self, hw):
        self.hw = hw
        rec = hw["rec_threads"]
        self.v["pre_t"].set(rec)
        self.v["train_t"].set(rec)
        lines = [f"OS: {hw['os']}", f"CPU: {hw['cpu']}  ({hw['threads']} logical threads)",
                 "  -> 12th Gen Intel detected" if hw["intel12"] else "  -> Not a 12th Gen Intel CPU (thread advice is generic)",
                 f"Suggested threads: {rec} (set sliders manually to match your P/E-core layout)",
                 f"GPU(s): {', '.join(hw['gpus']) or 'none detected'}",
                 "  -> AMD RX 6650 XT detected" if hw["amd_6650xt"] else "  -> RX 6650 XT not detected",
                 f"torch_directml available: {'YES' if hw['dml'] else 'NO'}" + ("" if hw["dml"] else f"  ({hw['dml_msg']})")]
        if hw["os"] == "Windows":
            lines.append("Suggested backend: CPU for training (recommended). DirectML: requirements-dml.txt (experimental).")
        else:
            lines.append("Suggested backend: ROCm on Linux (requirements-amd.txt).")
        self.hw_box.delete("1.0", "end")
        self.hw_box.insert("end", "\n".join(lines))

    def on_device(self, val):
        if val.startswith("DirectML"):
            self.dev_warn.configure(text="Warning: DirectML training is not stable and stock RVC does not support it. "
                                         "The app will check your setup and fall back to CPU if needed.", text_color="#f2c94c")
        else:
            self.dev_warn.configure(text="CPU mode: stable and recommended.", text_color="#6fcf97")

    # ---------- Pre-flight ----------
    def preflight(self):
        rvc = Path(self.v["rvc"].get())
        probs = []
        if not (rvc / "infer-web.py").exists():
            probs.append("RVC folder is not set or does not contain infer-web.py.")
            return probs
        if not self.v["py"].get() or not Path(self.v["py"].get()).exists():
            probs.append("Python path is not set. In Setup, select RVC's python.exe (e.g. RVC\\venv\\Scripts\\python.exe).")
            return probs
        data = Path(self.v["data"].get())
        if not self.v["skip_pre"].get():
            if not data.is_dir() or not any(f.suffix.lower() in AUDIO_EXT for f in data.rglob("*")):
                probs.append("Dataset folder is missing or contains no audio files.")
        sr = self.v["sr"].get()
        need = [rvc / "assets/hubert/hubert_base.pt", rvc / f"assets/pretrained_v2/f0G{sr}.pth",
                rvc / f"assets/pretrained_v2/f0D{sr}.pth"]
        if self.v["f0"].get() == "rmvpe":
            need.append(rvc / "assets/rmvpe/rmvpe.pt")
        probs += [f"Missing model file: {n.relative_to(rvc)} (run RVC's tools/download_models)" for n in need if not n.exists()]
        if not shutil.which("ffmpeg"):
            probs.append("ffmpeg not found in PATH. Install it and restart the app.")
        try:
            int(self.v["epochs"].get()); int(self.v["save"].get())
        except ValueError:
            probs.append("Epochs and Save frequency must be whole numbers.")
        return probs

    def resolve_device(self):
        if not self.v["device"].get().startswith("DirectML"):
            return "CPU", None
        if not self.hw:
            self.hw = detect_hardware(self.v["py"].get())
        if not self.hw["dml"]:
            return "CPU", FALLBACK_MSG + "\nTip: run  pip install -r requirements-dml.txt  to enable DirectML, or keep CPU mode."
        return "CPU", FALLBACK_MSG + "\n(torch_directml is installed, but stock RVC training has no DirectML path.)"

    # ---------- Run ----------
    def start(self):
        if self.proc or getattr(self, "worker", None) and self.worker.is_alive():
            return messagebox.showinfo("Busy", "Training is already running.")
        probs = self.preflight()
        if probs:
            return messagebox.showerror("Pre-flight check failed", "\n".join("- " + p for p in probs))
        dev, msg = self.resolve_device()
        if msg:
            messagebox.showwarning("Switching to CPU", msg)
        self.active_lbl.configure(text=f"Active compute device: {dev}")
        self.total_epochs = int(self.v["epochs"].get())
        self.steps.clear(); self.lgen.clear(); self.lmel.clear(); self.hinted.clear()
        self.log.delete("1.0", "end")
        self.stop_flag = False
        self.tabs.set("Monitor")
        self.worker = threading.Thread(target=self.pipeline, daemon=True)
        self.worker.start()

    def stop(self):
        self.stop_flag = True
        if self.proc:
            self.proc.terminate()
        self.q.put(("info", "Stop requested."))

    def run_cmd(self, args, env):
        self.q.put(("info", "$ " + " ".join(f'"{a}"' if " " in a else a for a in args)))
        self.proc = subprocess.Popen(args, cwd=self.v["rvc"].get(), env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                                     errors="replace", bufsize=1, creationflags=NOWIN)
        for line in self.proc.stdout:
            self.q.put(("log", line.rstrip()))
        code = self.proc.wait()
        self.proc = None
        return code

    def pipeline(self):
        rvc = Path(self.v["rvc"].get()); py = self.v["py"].get()
        name, sr = self.v["name"].get(), self.v["sr"].get()
        exp = rvc / "logs" / name
        exp.mkdir(parents=True, exist_ok=True)
        pre_t, tr_t = self.v["pre_t"].get(), self.v["train_t"].get()
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        steps = []
        if not self.v["skip_pre"].get():
            env_pre = dict(env, OMP_NUM_THREADS=str(pre_t), MKL_NUM_THREADS=str(pre_t))
            steps += [
                ("Preprocessing audio", [py, "infer/modules/train/preprocess.py", self.v["data"].get(),
                                         str(int(sr[:-1]) * 1000), str(pre_t), str(exp), "False",
                                         str(self.v["slice"].get())], env_pre),
                ("Extracting pitch", [py, "infer/modules/train/extract/extract_f0_print.py", str(exp), str(pre_t),
                                      self.v["f0"].get()], env_pre),
                ("Extracting features (CPU)", [py, "infer/modules/train/extract_feature_print.py", "cpu", "1", "0", "0",
                                               str(exp), "v2", "False"], env_pre)]
        env_tr = dict(env, OMP_NUM_THREADS=str(tr_t), MKL_NUM_THREADS=str(tr_t), CUDA_VISIBLE_DEVICES="")
        train = [py, "infer/modules/train/train.py", "-e", name, "-sr", sr, "-f0", "1", "-bs", str(self.v["bs"].get()),
                 "-te", str(self.total_epochs), "-se", self.v["save"].get(),
                 "-pg", f"assets/pretrained_v2/f0G{sr}.pth", "-pd", f"assets/pretrained_v2/f0D{sr}.pth",
                 "-l", "1", "-c", "0", "-sw", "1", "-v", "v2"]
        try:
            for label, args, e in steps:
                if self.stop_flag: return self.q.put(("done", "Stopped."))
                self.q.put(("stage", label))
                if self.run_cmd(args, e) != 0 and not self.stop_flag:
                    return self.q.put(("done", f"Step failed: {label}. See log."))
            if self.stop_flag: return self.q.put(("done", "Stopped."))
            self.q.put(("stage", "Preparing training files"))
            self.prepare_training(rvc, exp, sr)
            self.q.put(("stage", "Training"))
            code = self.run_cmd(train, env_tr)
            self.q.put(("done", "Training finished." if code == 0 and not self.stop_flag else "Training ended early. See log."))
        except Exception as ex:
            self.q.put(("log", f"Traceback: {ex}"))
            self.q.put(("done", "Failed."))

    def prepare_training(self, rvc, exp, sr):
        gt, fe, f0, f0n = exp / "0_gt_wavs", exp / "3_feature768", exp / "2a_f0", exp / "2b-f0nsf"
        rows = []
        for w in sorted(gt.glob("*.wav")):
            n = w.stem
            if all(p.exists() for p in (fe / f"{n}.npy", f0 / f"{n}.wav.npy", f0n / f"{n}.wav.npy")):
                rows.append("|".join(str(x).replace("\\", "/") for x in
                                     (w, fe / f"{n}.npy", f0 / f"{n}.wav.npy", f0n / f"{n}.wav.npy")) + "|0")
        if not rows:
            raise RuntimeError("No complete training samples found. Re-run preprocessing.")
        (exp / "filelist.txt").write_text("\n".join(rows), encoding="utf-8")
        cfg = exp / "config.json"
        if not cfg.exists():
            shutil.copy(rvc / "configs" / "v2" / f"{sr}.json", cfg)
        self.q.put(("info", f"Prepared {len(rows)} training samples."))

    # ---------- Log parsing / UI pump ----------
    FLOATS = re.compile(r"\[((?:-?\d+(?:\.\d+)?(?:e-?\d+)?,\s*){4,}-?[\d\.e-]+)\]")
    EPOCH = re.compile(r"Train Epoch:\s*(\d+)\s*\[(\d+)%\]")

    def handle_log(self, line):
        tag = "err" if ERR_PAT.search(line) and "loss" not in line.lower() else None
        self.log.insert("end", line + "\n", tag or ())
        for i, (pat, hint) in enumerate(HINTS):
            if pat.search(line) and i not in self.hinted:
                self.hinted.add(i)
                self.log.insert("end", "  >> " + hint + "\n", "hint")
        m = self.EPOCH.search(line)
        if m:
            ep, pct = int(m.group(1)), int(m.group(2))
            self.prog.set(min(1.0, pct / 100))
            self.prog_lbl.configure(text=f"Epoch {ep}/{self.total_epochs}  ({pct}% of this epoch)")
        m = self.FLOATS.search(line)
        if m:
            try:
                vals = [float(x) for x in m.group(1).split(",")]
                if len(vals) >= 6:
                    self.steps.append(vals[5] if vals[5] > 100 else len(self.steps))
                    self.lgen.append(vals[1]); self.lmel.append(vals[3])
            except ValueError:
                pass
        self.log.see("end")

    def style_ax(self):
        a = self.ax
        a.set_facecolor("#2b2b2b")
        a.tick_params(colors="white"); a.set_xlabel("step", color="white"); a.set_ylabel("loss", color="white")
        for s in a.spines.values(): s.set_color("gray")

    def redraw(self):
        self.ax.clear(); self.style_ax()
        if self.steps:
            self.ax.plot(self.steps, self.lgen, label="gen", color="#56ccf2")
            self.ax.plot(self.steps, self.lmel, label="mel", color="#f2994a")
            self.ax.legend(facecolor="#2b2b2b", labelcolor="white")
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def poll(self):
        dirty = False
        for _ in range(300):
            try:
                kind, data = self.q.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self.handle_log(data); dirty = True
            elif kind == "info":
                self.log.insert("end", data + "\n", "info")
            elif kind == "stage":
                self.prog_lbl.configure(text=data); self.log.insert("end", f"=== {data} ===\n", "info")
            elif kind == "hw":
                self.show_hw(data)
            elif kind == "done":
                self.prog_lbl.configure(text=data); self.log.insert("end", data + "\n", "info"); self.refresh_models()
        if dirty and time.time() - getattr(self, "_last", 0) > 1.5:
            self._last = time.time(); self.redraw()
        self.after(150, self.poll)

    # ---------- Models ----------
    def refresh_models(self):
        rvc = Path(self.v["rvc"].get())
        self.models = []
        if rvc.is_dir():
            for pat in ("assets/weights/*.pth", "logs/*/*.index", "logs/*/added_*.pth"):
                self.models += sorted(rvc.glob(pat))
        self.lb.delete(0, "end")
        for m in self.models:
            self.lb.insert("end", f"{m.relative_to(rvc)}   ({m.stat().st_size / 1e6:.1f} MB)")

    def open_models(self):
        sel = self.lb.curselection()
        d = self.models[sel[0]].parent if sel else Path(self.v["rvc"].get()) / "assets" / "weights"
        if d.exists() and platform.system() == "Windows":
            os.startfile(d)
        elif d.exists():
            subprocess.Popen(["xdg-open", str(d)])

    def start_infer(self):
        rvc = self.v["rvc"].get()
        if not Path(rvc, "infer-web.py").exists():
            return messagebox.showerror("RVC", "Set a valid RVC folder first.")
        subprocess.Popen([self.v["py"].get(), "infer-web.py"], cwd=rvc, creationflags=NOWIN,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    App().mainloop()
