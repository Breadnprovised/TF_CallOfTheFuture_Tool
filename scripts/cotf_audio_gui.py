#!/usr/bin/env python3
"""
cotf_audio_gui.py - audio browser for Transformers: Call of the Future (PS2)

Pick the game's folder (the extracted disc: SLPM_654.07, D_AUDIO.BIN,
VOICE.BIN, D_SE.BIN, ...). Every piece of audio is listed: the music tracks
(D_AUDIO), the voice clips (VOICE.BIN) and the sound-effect samples (D_SE).
Click one to see its waveform, play it, and export the selection or the
whole list as .wav files.

    python3 cotf_audio_gui.py [GAME_FOLDER]

Requires Python 3.8+ with tkinter, numpy and Pillow; playback uses pyglet
(pip install "pyglet>=2.1"; on Windows it falls back to the built-in
winsound module, which can only play from the start). Keep the other
scripts of this folder next to it.
"""

import hashlib
import json
import os
import queue
import sys
import threading
import time
import tkinter as tk
from collections import OrderedDict
from tkinter import filedialog, messagebox, ttk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from cotf_core import find_game_root, load_archives
    from cotf_export import safe
    import cotf_audio as AU
except ImportError:
    tk.Tk().withdraw()
    messagebox.showerror("Missing file",
                         "cotf_core.py, cotf_export.py and cotf_audio.py must be in "
                         "the same folder as this script.")
    raise SystemExit(1)

import numpy as np
from PIL import Image, ImageDraw, ImageTk

APP_TITLE = "Call of the Future Audio Browser"
CONFIG = os.path.join(os.path.expanduser("~"), ".cotf_audio_gui.json")

COLUMNS = [  # id, heading, width, anchor
    ("file", "Entry", 110, "w"),
    ("name", "Name", 150, "w"),
    ("kind", "Type", 100, "w"),
    ("len", "Length", 70, "e"),
    ("rate", "Rate", 82, "e"),
    ("ch", "Channels", 76, "center"),
    ("note", "Note", 130, "w"),
    ("line", "Dialogue", 320, "w"),
]
KINDS = {"music": "music", "voice": "voice", "sound": "sound effect"}
TYPE_FILTERS = ["All", "Music", "Voices", "Sound effects"]
TYPE_KIND = {"Music": "music", "Voices": "voice", "Sound effects": "sound"}


def fmt_time(t):
    m, s = divmod(max(t, 0.0), 60)
    return f"{int(m)}:{s:04.1f}"


# ----------------------------------------------------------------------------
# Playback
# ----------------------------------------------------------------------------
class Player:
    """Plays 16-bit PCM. Uses pyglet.media (pause, seek, loop); on Windows
    without pyglet, winsound (play from the start / stop only)."""

    def __init__(self):
        self.backend = None
        self.error = ""
        self._p = None
        self._len = 0.0
        self._start = 0.0
        self._t0 = None
        try:
            import pyglet
            pyglet.options["shadow_window"] = False
            pyglet.options["audio"] = ("xaudio2", "directsound", "openal", "pulse", "silent")
            import pyglet.media                       # noqa: F401
            from pyglet.media.codecs.wave import WaveDecoder
            self._pyglet, self._decoder = pyglet, WaveDecoder
            drv = pyglet.media.get_audio_driver()
            self.backend = "pyglet"
            if drv is None or "Silent" in type(drv).__name__:
                self.error = "no sound device found (pyglet plays silently)"
        except Exception as ex:                       # noqa: BLE001
            self.error = f"pyglet audio unavailable ({ex})"
            if sys.platform.startswith("win"):
                import winsound
                self._ws = winsound
                self.backend = "winsound"

    @property
    def can_seek(self):
        return self.backend == "pyglet"

    def load(self, wav, length):
        """Prepare a .wav (bytes) for playing from 0."""
        self.stop()
        self._len = length
        self._wav = wav
        if self.backend == "pyglet":
            import io
            src = self._pyglet.media.load("sound.wav", file=io.BytesIO(wav), streaming=False,
                                          decoder=self._decoder())
            self._p = self._pyglet.media.Player()
            self._p.queue(src)

    def play(self):
        if self.backend == "pyglet" and self._p is not None:
            self._p.play()
        elif self.backend == "winsound":
            self._ws.PlaySound(self._wav, self._ws.SND_MEMORY | self._ws.SND_ASYNC)
            self._t0 = time.monotonic()

    def pause(self):
        if self.backend == "pyglet" and self._p is not None:
            self._p.pause()
        elif self.backend == "winsound":
            self.stop()

    def stop(self):
        if self.backend == "pyglet" and self._p is not None:
            self._p.pause()
            self._p.delete()
            self._p = None
        elif self.backend == "winsound":
            self._ws.PlaySound(None, 0)
            self._t0 = None

    @property
    def playing(self):
        if self.backend == "pyglet":
            return self._p is not None and self._p.playing
        if self.backend == "winsound":
            return self._t0 is not None and time.monotonic() - self._t0 < self._len
        return False

    @property
    def time(self):
        if self.backend == "pyglet":
            return self._p.time if self._p is not None else 0.0
        if self.backend == "winsound" and self._t0 is not None:
            return min(time.monotonic() - self._t0, self._len)
        return 0.0

    def seek(self, t):
        if self.backend == "pyglet" and self._p is not None:
            self._p.seek(max(0.0, min(t, self._len)))

    def set_volume(self, v):
        if self.backend == "pyglet" and self._p is not None:
            self._p.volume = v

    def tick(self):
        if self.backend == "pyglet":
            try:
                self._pyglet.clock.tick()
                self._pyglet.app.platform_event_loop.dispatch_posted_events()
            except Exception:                         # noqa: BLE001
                pass


# ----------------------------------------------------------------------------
# List rows
# ----------------------------------------------------------------------------
class Row:
    __slots__ = ("s", "rel", "dkey", "silent")

    def __init__(self, s):
        self.s, self.rel = s, s.rel
        self.dkey = None
        self.silent = False

    @property
    def kind(self):
        return KINDS[self.s.kind]

    def values(self):
        s = self.s
        note = s.note
        if self.silent:
            note = "silent" + (f" · {note}" if note else "")
        if s.kind == "voice" and s.scene is not None:
            note = (f"chapter {s.scene}" + (f" · {note}" if note else ""))
        line = (f"{s.speaker}: {s.text}" if s.speaker else s.text) if s.text else ""
        return (self.rel, s.name, self.kind, fmt_time(s.duration), f"{s.rate:,} Hz",
                "stereo" if s.channels == 2 else "mono", note, line)

    def sort_key(self, col):
        s = self.s
        return {"file": (s.kind, s.rel), "name": (s.name.lower(),), "kind": (s.kind, s.rel),
                "len": (s.duration,), "rate": (s.rate, s.rel), "ch": (s.channels, s.rel),
                "note": (s.note, s.rel), "line": (s.speaker.lower(), s.text.lower(), s.rel)}[col]


class App(tk.Tk):
    def __init__(self, start_folder=None):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1280x760")
        self.minsize(900, 480)
        self.rows = []
        self.visible = []
        self.root_dir = None
        self.sort_col, self.sort_rev = "file", False
        self.q = queue.Queue()
        self.worker = None
        self.stop_flag = threading.Event()
        self._filter_job = None
        self.pcm_cache = OrderedDict()    # row index -> int16 (samples, channels)
        self.current = None               # row index loaded in the player
        self._wave_img = None
        self._wave_for = None
        self._decoding = None
        self.player = Player()
        self.cfg = self._load_cfg()
        self._build_ui()
        self.after(40, self._poll)
        if start_folder:
            self.after(100, lambda: self.open_folder(start_folder))
        else:
            self._message("Open your game folder to begin\n(File ▸ Open game folder…)")
            self.after(300, self.ask_folder)

    # ---------------------------------------------------------------- UI --
    def _build_ui(self):
        style = ttk.Style(self)
        if "clam" in style.theme_names() and sys.platform.startswith("linux"):
            style.theme_use("clam")
        menu = tk.Menu(self)
        fm = tk.Menu(menu, tearoff=0)
        fm.add_command(label="Open game folder…", accelerator="Ctrl+O", command=self.ask_folder)
        fm.add_command(label="Rescan", accelerator="F5", command=self.rescan)
        fm.add_separator()
        fm.add_command(label="Export selected…", accelerator="Ctrl+E", command=self.export_selected)
        fm.add_command(label="Export all listed…", command=self.export_listed)
        fm.add_separator()
        fm.add_command(label="Quit", command=self._on_close)
        menu.add_cascade(label="File", menu=fm)
        self.config(menu=menu)
        self.bind("<Control-o>", lambda e: self.ask_folder())
        self.bind("<F5>", lambda e: self.rescan())
        self.bind("<Control-e>", lambda e: self.export_selected())

        bar = ttk.Frame(self, padding=(6, 6, 6, 2))
        bar.pack(fill="x")
        ttk.Button(bar, text="Open game folder…", command=self.ask_folder).pack(side="left")
        ttk.Button(bar, text="Rescan", command=self.rescan).pack(side="left", padx=(4, 12))
        ttk.Label(bar, text="Search:").pack(side="left")
        self.search = tk.StringVar()
        self.search.trace_add("write", lambda *a: self._schedule_filter())
        se = ttk.Entry(bar, textvariable=self.search, width=18)
        se.pack(side="left", padx=(4, 10))
        self.bind("<Control-f>", lambda e: se.focus_set())
        ttk.Label(bar, text="Type:").pack(side="left")
        self.type_filter = tk.StringVar(value="All")
        tb = ttk.Combobox(bar, textvariable=self.type_filter, width=13, state="readonly", values=TYPE_FILTERS)
        tb.pack(side="left", padx=(4, 10))
        tb.bind("<<ComboboxSelected>>", lambda e: self.apply_filter())
        self.dedupe = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Hide duplicates and silence", variable=self.dedupe,
                        command=self.apply_filter).pack(side="left", padx=(0, 10))
        ttk.Button(bar, text="Export all listed…", command=self.export_listed).pack(side="right")
        ttk.Button(bar, text="Export selected…", command=self.export_selected).pack(side="right", padx=4)

        self.folder_lbl = ttk.Label(self, text="No folder open", padding=(8, 0), foreground="#666")
        self.folder_lbl.pack(fill="x")

        pane = ttk.PanedWindow(self, orient="horizontal")
        pane.pack(fill="both", expand=True, padx=6, pady=4)
        left = ttk.Frame(pane)
        self.tree = ttk.Treeview(left, columns=[c[0] for c in COLUMNS], show="headings", selectmode="extended")
        for cid, head, w, anchor in COLUMNS:
            self.tree.heading(cid, text=head, command=lambda c=cid: self.sort_by(c))
            self.tree.column(cid, width=w, anchor=anchor, stretch=(cid in ("name", "line")))
        vs = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vs.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vs.grid(row=0, column=1, sticky="ns")
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.on_select())
        self.tree.bind("<Double-1>", lambda e: self.play_selected(restart=True))
        self.tree.bind("<Return>", lambda e: self.play_selected(restart=True))
        self.tree.bind("<space>", lambda e: (self.toggle_play(), "break")[1])
        self.tree.bind("<Button-3>", self._context_menu)
        pane.add(left, weight=5)

        right = ttk.Frame(pane, padding=(6, 0, 0, 0))
        ctl = ttk.Frame(right)
        ctl.pack(fill="x")
        self.play_btn = ttk.Button(ctl, text="Play", width=9, command=self.toggle_play)
        self.play_btn.pack(side="left")
        ttk.Button(ctl, text="Stop", width=8, command=self.stop).pack(side="left", padx=4)
        self.loop_on = tk.BooleanVar(value=bool(self.cfg.get("loop", True)))
        ttk.Checkbutton(ctl, text="Loop", variable=self.loop_on, command=self._save_cfg).pack(side="left", padx=6)
        ttk.Label(ctl, text="Volume:").pack(side="left", padx=(10, 2))
        self.volume = tk.DoubleVar(value=float(self.cfg.get("volume", 0.8)))
        ttk.Scale(ctl, from_=0.0, to=1.0, variable=self.volume, length=90,
                  command=lambda v: self.player.set_volume(float(v))).pack(side="left")
        self.pos_lbl = ttk.Label(right, text="", font=("TkFixedFont", 10), anchor="e")
        self.pos_lbl.pack(fill="x")

        cf = ttk.Frame(right, relief="sunken", borderwidth=1)
        cf.pack(fill="both", expand=True, pady=6)
        self.canvas = tk.Canvas(cf, background="#1e2024", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self._draw_wave(force=True))
        self.canvas.bind("<Button-1>", self._on_wave_click)
        self.canvas.bind("<B1-Motion>", self._on_wave_click)
        self.info = ttk.Label(right, text="", justify="left", font=("TkFixedFont", 9), wraplength=370)
        self.info.pack(fill="x")
        self.info.bind("<Configure>", lambda e: self.info.configure(wraplength=max(200, e.width - 4)))
        pane.add(right, weight=4)

        sb = ttk.Frame(self, padding=(6, 2))
        sb.pack(fill="x", side="bottom")
        self.status = ttk.Label(sb, text="Ready")
        self.status.pack(side="left", fill="x", expand=True)
        self.stop_btn = ttk.Button(sb, text="Stop", command=self.stop_flag.set, state="disabled")
        self.stop_btn.pack(side="right")
        self.prog = ttk.Progressbar(sb, length=240, mode="determinate")
        self.prog.pack(side="right", padx=6)

        self.menu_ctx = tk.Menu(self, tearoff=0)
        self.menu_ctx.add_command(label="Play", command=lambda: self.play_selected(restart=True))
        self.menu_ctx.add_command(label="Export selected…", command=self.export_selected)
        self.menu_ctx.add_separator()
        self.menu_ctx.add_command(label="Copy name", command=self._copy_name)
        self.menu_ctx.add_command(label="Show this bank's samples", command=self._filter_to_group)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------ config --
    def _load_cfg(self):
        try:
            with open(CONFIG) as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_cfg(self):
        self.cfg.update(loop=bool(self.loop_on.get()), volume=float(self.volume.get()))
        try:
            with open(CONFIG, "w") as f:
                json.dump(self.cfg, f)
        except Exception:
            pass

    def _on_close(self):
        self.stop_flag.set()
        self.player.stop()
        self._save_cfg()
        self.destroy()

    # ------------------------------------------------------------ scanning --
    def ask_folder(self):
        d = filedialog.askdirectory(title="Select the game folder (with SLPM_654.07, D_AUDIO.BIN, VOICE.BIN, D_SE.BIN)",
                                    initialdir=self.cfg.get("last_folder") or os.getcwd())
        if d:
            self.open_folder(d)

    def rescan(self):
        if self.root_dir:
            self.open_folder(self.root_dir)

    def open_folder(self, folder):
        if self._busy():
            messagebox.showinfo(APP_TITLE, "Please wait for the current job, or press Stop.")
            return
        folder = os.path.abspath(folder)
        if os.path.isfile(folder):
            folder = os.path.dirname(folder)
        folder = find_game_root(folder) or folder
        if not os.path.isdir(folder):
            messagebox.showerror(APP_TITLE, f"Not a folder:\n{folder}")
            return
        self.stop()
        self.root_dir = folder
        self.cfg["last_folder"] = folder
        self._save_cfg()
        self.folder_lbl.config(text=folder)
        self.title(f"{APP_TITLE} — {os.path.basename(folder) or folder}")
        self.rows = []
        self.visible = []
        self.pcm_cache.clear()
        self.current = None
        self.tree.delete(*self.tree.get_children())
        self._message("Scanning…")
        self._start(self._scan_worker, folder)

    def _scan_worker(self, folder):
        self.q.put(("progress", 0, 4, "Reading the file tables…"))
        try:
            arcs = load_archives(folder)
        except Exception as ex:                       # noqa: BLE001
            self.q.put(("scan_error", str(ex)))
            return
        warnings = []
        for k, (what, fn) in enumerate((("music (D_AUDIO)", lambda: AU.scan_music(arcs)),
                                        ("voices (VOICE.BIN)", lambda: AU.scan_voices(folder, self.stop_flag.is_set)),
                                        ("sound effects (D_SE)", lambda: AU.scan_sounds(arcs)))):
            if self.stop_flag.is_set():
                break
            self.q.put(("progress", k + 1, 4, f"Reading {what}…"))
            try:
                sounds = fn()
                if sounds and sounds[0].kind == "voice":
                    self.q.put(("progress", k + 1, 4, "Reading the voice lines from the story scripts…"))
                    try:
                        if not AU.label_voices(arcs, sounds, folder):
                            warnings.append("voice lines not found (D_SCE.BIN / D_MESS.BIN)")
                    except Exception as ex:           # noqa: BLE001
                        warnings.append(f"voice lines: {ex}")
            except Exception as ex:                   # noqa: BLE001
                warnings.append(f"{what}: {ex}")
                sounds = []
            if not sounds:
                warnings.append(f"no {what} found")
            rows = [Row(s) for s in sounds]
            # duplicates (byte-identical data) and silent clips
            for r in rows:
                if self.stop_flag.is_set():
                    break
                try:
                    raw = r.s.raw()
                except OSError:
                    continue
                r.dkey = (r.s.kind, r.s.rate, hashlib.sha1(raw).digest())
                body = np.frombuffer(raw[:len(raw) // 16 * 16], np.uint8).reshape(-1, 16)[:, 2:]
                r.silent = not body.any()
            self.q.put(("rows", rows))
        self.q.put(("scan_done", warnings, self.stop_flag.is_set()))

    def _busy(self):
        return self.worker is not None and self.worker.is_alive()

    def _start(self, fn, *args):
        self.stop_flag.clear()
        self.stop_btn.config(state="normal")
        self.worker = threading.Thread(target=fn, args=args, daemon=True)
        self.worker.start()

    def _poll(self):
        try:
            for _ in range(200):
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    _, i, n, text = msg
                    self.prog.config(maximum=max(n, 1), value=i)
                    self.status.config(text=text)
                elif kind == "rows":
                    self.rows.extend(msg[1])
                    self.apply_filter(keep_scroll=True)
                elif kind == "scan_error":
                    self.stop_btn.config(state="disabled")
                    self.status.config(text="Not a game folder")
                    self._message(f"{msg[1]}\n\nPick the game folder: the one with\n"
                                  "SLPM_654.07 and D_AUDIO.BIN, VOICE.BIN, D_SE.BIN.")
                elif kind == "scan_done":
                    _, warnings, stopped = msg
                    self.stop_btn.config(state="disabled")
                    self.prog.config(value=0)
                    self.apply_filter()
                    for w in warnings:
                        print("note:", w, file=sys.stderr)
                    self._status_counts(stopped, warnings)
                    if not self.rows:
                        self._message("No audio found in this folder.\nPick the folder with SLPM_654.07 and\n"
                                      "D_AUDIO.BIN / VOICE.BIN / D_SE.BIN.")
                    elif not self.tree.selection():
                        kids = self.tree.get_children()
                        if kids:
                            self.tree.selection_set(kids[0])
                            self.tree.focus(kids[0])
                elif kind == "decoded":
                    _, idx, pcm, err, then_play = msg
                    self._decoding = None
                    if err:
                        self.status.config(text=f"Could not decode {self.rows[idx].s.name}: {err}")
                        continue
                    self.pcm_cache[idx] = pcm
                    while len(self.pcm_cache) > 12:
                        self.pcm_cache.popitem(last=False)
                    if self._sel_index() == idx:
                        self._draw_wave(force=True)
                        if then_play:
                            self._play_loaded(idx)
                elif kind == "export_done":
                    _, n, fails, dest, stopped = msg
                    self.stop_btn.config(state="disabled")
                    text = f"Exported {n:,} sound(s) to {dest}" + (" (stopped)" if stopped else "")
                    if fails:
                        text += f" — {len(fails)} failed"
                        for f in fails:
                            print("export failed:", f, file=sys.stderr)
                    self.status.config(text=text)
                    if fails:
                        messagebox.showwarning(APP_TITLE, text + ":\n\n" + "\n".join(fails[:15]))
        except queue.Empty:
            pass
        self._tick_playback()
        self.after(40, self._poll)

    def _status_counts(self, stopped=False, warnings=()):
        n = {k: sum(1 for r in self.rows if r.s.kind == k) for k in KINDS}
        s = (f"{n['music']} music tracks, {n['voice']:,} voice clips, {n['sound']:,} sound-effect samples")
        if len(self.visible) != len(self.rows):
            s += f" — {len(self.visible):,} shown"
        if stopped:
            s += " (stopped)"
        missing = [w for w in warnings if w.startswith("no ")]
        if missing:
            s += " — " + "; ".join(missing)
        if self.player.error:
            s += f" — playback: {self.player.error}"
        self.status.config(text=s)

    # ------------------------------------------------------------ list --
    def _schedule_filter(self):
        if self._filter_job:
            self.after_cancel(self._filter_job)
        self._filter_job = self.after(200, self.apply_filter)

    def apply_filter(self, keep_scroll=False):
        self._filter_job = None
        terms = self.search.get().lower().split()
        want = TYPE_KIND.get(self.type_filter.get())
        seen = set()
        vis = []
        for i, r in enumerate(self.rows):
            s = r.s
            if want and s.kind != want:
                continue
            if terms:
                hay = (f"{r.rel.lower()} {s.name.lower()} {r.kind} {s.group.lower()} {s.rate} {s.note.lower()} "
                       f"{s.speaker.lower()} {s.text.lower()}")
                if not all(t in hay for t in terms):
                    continue
            if self.dedupe.get():
                if r.silent:
                    continue
                if r.dkey is not None:
                    if r.dkey in seen:
                        continue
                    seen.add(r.dkey)
            vis.append(i)
        vis.sort(key=lambda i: self.rows[i].sort_key(self.sort_col), reverse=self.sort_rev)
        if vis == self.visible:
            return
        sel = set(self.tree.selection())
        top = self.tree.yview()[0]
        self.visible = vis
        self.tree.delete(*self.tree.get_children())
        for i in vis:
            self.tree.insert("", "end", iid=str(i), values=self.rows[i].values())
        keep = [s for s in sel if self.tree.exists(s)]
        if keep:
            self.tree.selection_set(keep)
            if not keep_scroll:
                self.tree.see(keep[0])
        if keep_scroll:
            self.tree.yview_moveto(top)
        if not self._busy():
            self._status_counts()

    def sort_by(self, col):
        if self.sort_col == col:
            self.sort_rev = not self.sort_rev
        else:
            self.sort_col, self.sort_rev = col, False
        for cid, head, *_ in COLUMNS:
            arrow = (" ▼" if self.sort_rev else " ▲") if cid == col else ""
            self.tree.heading(cid, text=head + arrow)
        self.visible = None
        self.apply_filter()

    def selected_rows(self):
        return [self.rows[int(i)] for i in self.tree.selection()]

    def _sel_index(self):
        sel = self.tree.selection()
        if not sel:
            return None
        f = self.tree.focus()
        return int(f if f in sel else sel[0])

    def _context_menu(self, ev):
        row = self.tree.identify_row(ev.y)
        if row and row not in self.tree.selection():
            self.tree.selection_set(row)
        if self.tree.selection():
            self.menu_ctx.tk_popup(ev.x_root, ev.y_root)

    def _copy_name(self):
        rs = self.selected_rows()
        if rs:
            self.clipboard_clear()
            self.clipboard_append("\n".join(r.s.name for r in rs))

    def _filter_to_group(self):
        rs = self.selected_rows()
        if rs:
            self.type_filter.set("All")
            self.search.set(rs[0].rel)
            self.apply_filter()

    # ------------------------------------------------------------ preview / playback --
    def _message(self, text):
        self.canvas.delete("all")
        w, h = max(self.canvas.winfo_width(), 200), max(self.canvas.winfo_height(), 200)
        self.canvas.create_text(w // 2, h // 2, text=text, fill="#ccc", justify="center",
                                font=("TkDefaultFont", 11))
        self.info.config(text="")
        self._wave_for = None

    def _request(self, idx, then_play=False):
        """Decode row idx in the background (music takes a second or two)."""
        if idx in self.pcm_cache:
            self.pcm_cache.move_to_end(idx)
            if then_play:
                self._play_loaded(idx)
            return
        if self._decoding == (idx, then_play):
            return
        self._decoding = (idx, then_play)
        if then_play or self.rows[idx].s.kind == "music":
            self.status.config(text=f"Decoding {self.rows[idx].s.name}…")
        s = self.rows[idx].s

        def run():
            try:
                pcm = s.pcm()
                self.q.put(("decoded", idx, pcm, None, then_play))
            except Exception as ex:                   # noqa: BLE001
                self.q.put(("decoded", idx, None, str(ex), then_play))
        threading.Thread(target=run, daemon=True).start()

    def on_select(self):
        idx = self._sel_index()
        if idx is None:
            return
        r = self.rows[idx]
        s = r.s
        loop = (f"loop {fmt_time(s.loop[0] / s.rate)} – {fmt_time(s.loop[1] / s.rate)}"
                if s.loop else "no loop")
        info = (f"{r.rel}   {s.name}   {r.kind}\n"
                f"{fmt_time(s.duration)}   {s.samples:,} samples   {s.rate:,} Hz   "
                f"{'stereo' if s.channels == 2 else 'mono'}   {loop}\n"
                f"{os.path.basename(s.path)} @0x{s.offset:X}, {s.size:,} bytes of PS-ADPCM"
                + ("   (silent)" if r.silent else ""))
        if s.kind == "voice":
            if s.text:
                info += f"\n{s.speaker + ': ' if s.speaker else ''}{s.text}"
                info += f"\n(story chapter {s.scene}: D_SCE {s.scene:03d}, text D_MESS {AU.FIRST_SCENE_TEXT + s.scene:03d})"
            info += f"\nvoice sample rate {s.rate} Hz is inferred (the file doesn't store one)"
        n = len(self.tree.selection())
        if n > 1:
            info += f"\n{n} sounds selected"
        self.info.config(text=info)
        self._draw_wave(force=True)
        if idx not in self.pcm_cache:
            self._request(idx)

    def _draw_wave(self, force=False):
        idx = self._sel_index()
        if idx is None:
            return
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        key = (idx, cw, ch)
        if not force and key == self._wave_for:
            return
        self.canvas.delete("all")
        pcm = self.pcm_cache.get(idx)
        if pcm is None:
            self.canvas.create_text(cw // 2, ch // 2, text="Decoding…", fill="#888")
            self._wave_for = None
            return
        img = Image.new("RGB", (cw, ch), (30, 32, 36))
        d = ImageDraw.Draw(img)
        nch = pcm.shape[1]
        lane = ch / nch
        n = len(pcm)
        s = self.rows[idx].s
        x_loop = int(s.loop[0] / n * cw) if (s.loop and n) else None
        edges = (np.arange(cw) * n // cw if n >= cw else np.arange(n)) if n else None
        for c in range(nch):
            mid = lane * c + lane / 2
            d.line([(0, mid), (cw, mid)], fill=(60, 64, 72))
            if not n:
                continue
            x = pcm[:, c].astype(np.int32)
            lo = np.minimum.reduceat(x, edges)
            hi = np.maximum.reduceat(x, edges)
            cnt = np.diff(np.r_[edges, n])
            rms = np.sqrt(np.add.reduceat(x.astype(np.float64) ** 2, edges) / np.maximum(cnt, 1))
            # one column per pixel (long sounds), or spread out (short ones)
            xs = list(range(len(edges))) if n >= cw else (edges * cw // max(n, 1)).tolist()
            k = (lane / 2 - 3) / 32768.0
            for px, h1, l1, r1 in zip(xs, hi.tolist(), lo.tolist(), rms.tolist()):
                if h1 or l1:
                    d.line([(px, mid - h1 * k), (px, mid - l1 * k)], fill=(70, 120, 180))
                    d.line([(px, mid - r1 * k), (px, mid + r1 * k)], fill=(140, 195, 250))
            if nch == 2:
                d.text((6, lane * c + 4), "L" if c == 0 else "R", fill=(150, 155, 165))
        if x_loop is not None:
            for y in range(0, ch, 6):
                d.line([(x_loop, y), (x_loop, y + 3)], fill=(240, 190, 80))
            d.text((x_loop + 4, ch - 14), "loop start", fill=(240, 190, 80))
        self._wave_img = ImageTk.PhotoImage(img)
        self.canvas.create_image(0, 0, image=self._wave_img, anchor="nw")
        self.canvas.create_line(0, 0, 0, ch, fill="#ffffff", width=2, tags="head")
        self._wave_for = key
        self._update_head()

    def _update_head(self):
        idx = self._sel_index()
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        if idx is not None and idx == self.current:
            s = self.rows[idx].s
            t = self.player.time
            x = int(t / max(s.duration, 1e-6) * cw)
            self.canvas.coords("head", x, 0, x, ch)
            self.pos_lbl.config(text=f"{fmt_time(t)} / {fmt_time(s.duration)}")
        else:
            self.canvas.coords("head", -5, 0, -5, ch)
            if idx is not None:
                self.pos_lbl.config(text=f"0:00.0 / {fmt_time(self.rows[idx].s.duration)}")

    def play_selected(self, restart=False):
        idx = self._sel_index()
        if idx is None:
            return
        if self.player.backend is None:
            messagebox.showinfo(APP_TITLE, "Playback needs pyglet:\n\n    pip install \"pyglet>=2.1\"\n\n"
                                "(Exporting works without it.)")
            return
        if idx == self.current and not restart:
            self.player.play()
        else:
            self._request(idx, then_play=True)
        self.play_btn.config(text="Pause")

    def _play_loaded(self, idx):
        s = self.rows[idx].s
        pcm = self.pcm_cache[idx]
        self.player.load(AU.wav_bytes(pcm, s.rate), len(pcm) / s.rate)
        self.player.set_volume(float(self.volume.get()))
        self.current = idx
        self.player.play()
        self.play_btn.config(text="Pause")
        self._status_counts()

    def toggle_play(self):
        if self.player.playing:
            self.player.pause()
            self.play_btn.config(text="Play")
        else:
            self.play_selected()

    def stop(self):
        self.player.stop()
        self.current = None
        self.play_btn.config(text="Play")
        self._update_head()

    def _on_wave_click(self, ev):
        idx = self._sel_index()
        if idx is None or idx not in self.pcm_cache or not self.player.can_seek:
            return
        s = self.rows[idx].s
        t = max(0.0, min(1.0, ev.x / max(self.canvas.winfo_width(), 1))) * s.duration
        if self.current != idx:
            self._play_loaded(idx)
        self.player.seek(t)
        self._update_head()

    def _tick_playback(self):
        self.player.tick()
        if self.current is None:
            if self.play_btn.cget("text") != "Play" and self._decoding is None:
                self.play_btn.config(text="Play")
            return
        s = self.rows[self.current].s
        t = self.player.time
        if self.loop_on.get() and self.player.can_seek:
            if s.loop and t >= s.loop[1] / s.rate - 0.02:
                self.player.seek(s.loop[0] / s.rate + (t - s.loop[1] / s.rate))
            elif not s.loop and t >= s.duration - 0.02:
                self.player.seek(0.0)
                self.player.play()
        want = "Pause" if self.player.playing else "Play"
        if self.play_btn.cget("text") != want and self._decoding is None:
            self.play_btn.config(text=want)
        self._update_head()

    # ------------------------------------------------------------ export --
    def export_selected(self):
        self._export(self.selected_rows(), "selected")

    def export_listed(self):
        self._export([self.rows[i] for i in self.visible], "listed")

    def _export(self, rows, what):
        if self._busy():
            messagebox.showinfo(APP_TITLE, "Please wait for the current job, or press Stop.")
            return
        if not rows:
            messagebox.showinfo(APP_TITLE, f"No {what} sounds to export.")
            return
        dest = filedialog.askdirectory(title=f"Export {len(rows):,} sound(s) as .wav to…",
                                       initialdir=self.cfg.get("last_export") or os.getcwd())
        if not dest:
            return
        self.cfg["last_export"] = dest
        self._save_cfg()
        self._start(self._export_worker, list(rows), dest)

    def _export_worker(self, rows, dest):
        done, fails, n = 0, [], len(rows)
        last = 0
        for r in rows:
            if self.stop_flag.is_set():
                break
            s = r.s
            out_dir = os.path.join(dest, *s.group.replace(" ", "/").split("/"))
            try:
                os.makedirs(out_dir, exist_ok=True)
                AU.write_wav(os.path.join(out_dir, safe(s.name.replace(" ", "_")) + ".wav"), s)
                done += 1
            except Exception as ex:                   # noqa: BLE001
                fails.append(f"{s.name}: {ex}")
            now = time.monotonic()
            if now - last > 0.05:
                last = now
                self.q.put(("progress", done + len(fails), n, f"Exporting {s.name}"))
        voices = [r.s for r in rows if r.s.kind == "voice" and r.s.text]
        if voices:
            try:
                AU.write_dialogue_csv(os.path.join(dest, "VOICE", "dialogue.csv"), voices)
            except Exception as ex:                   # noqa: BLE001
                fails.append(f"dialogue.csv: {ex}")
        self.q.put(("progress", n, n, "Export finished"))
        self.q.put(("export_done", done, fails, dest, self.stop_flag.is_set()))


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else None
    App(folder).mainloop()


if __name__ == "__main__":
    main()
