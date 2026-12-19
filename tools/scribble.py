"""Open a photo, scribble on its gray version, colorize, and compare - in one window.

    python tools/scribble.py [image] [--max-size 800]

Opening an image converts it to gray (YIQ luma, as colorize does), downscaled
so its longest side is at most --max-size (the "Max size" box; it applies the
next time an image is opened). Colorize runs `colorize()` in the background
with the chosen system and solver (progress bars go to the terminal), then
shows the result next to the original.

Views: 1 Scribble, 2 Result, 3 Original, 4 Compare (original | result),
5 Gallery (original next to every result kept so far, with their PSNR).
Left drag draws (in the Scribble view), right click picks the original's
color under the cursor, the mouse wheel or [ and ] change the brush size,
E toggles the eraser, Ctrl+Z undoes, Ctrl+R colorizes with the chosen model,
Ctrl+B runs both models (quadratic = paper, TV = extension) and opens the Gallery.

Model "tv" is Huber-TV solved with Chambolle-Pock (see
varedit/colorization/tv.py); the "Huber" box sets its parameter (0 = pure TV). Every run
is added to the Gallery (up to 6, newest last); "Clear results" empties it.

Saving as data/NAME.png writes lossless files:

    data/NAME_gray.png        the gray image
    data/NAME_marked.png      the gray image with the scribbles
    data/NAME_mask.png        where the scribbles are
    data/NAME_colorized.png   the last result, if any
    data/NAME_comparison.png  the Gallery as one labelled image, if any results

so that `python -m varedit.colorization data/NAME_gray.png data/NAME_marked.png
--mask data/NAME_mask.png` reproduces it. The mask matters for scribbles whose
color is a neutral gray, which `extract_scribbles` cannot see. Strokes are
drawn without antialiasing, so every scribbled pixel carries exactly the
chosen color.
"""
import argparse
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from varedit.colorization import MODELS, SOLVERS, SYSTEMS, chroma_rmse, colorize, psnr
from varedit.colorization.color import luminance

PALETTE = ["#e34948", "#eb6834", "#eda100", "#f5e050", "#1baf7a", "#008300",
           "#2a78d6", "#6250d6", "#e87ba4", "#8b5a2b", "#ffffff", "#000000"]
MAX_UNDO = 50
MAX_BRUSH = 200
SIZES = ("400", "600", "800", "1200", "full")
VIEWS = ("scribble", "result", "original", "compare", "gallery")
MAX_RESULTS = 6


def to_array(img):
    return np.asarray(img, dtype=float) / 255.0


def to_image(arr):
    return Image.fromarray(np.round(np.clip(arr, 0, 1) * 255).astype(np.uint8))


class ScribbleApp:
    def __init__(self, root, max_size=800):
        self.root = root
        self.path = None
        self.original = None    # RGB as opened (downscaled), for picking and comparing
        self.gray = None        # gray RGB image
        self.color = None       # RGB layer holding the scribble colors
        self.mask = None        # L layer, 255 where scribbled
        self.result = None      # last colorized RGB image
        self.results = []       # Gallery: dicts with img, label, info, edits
        self.is_color = False   # whether the opened image has color to compare with
        self.undo = []
        self.edits = 0          # bumped on every change, to flag a stale result
        self.result_edits = None
        self.job = None
        self.last_run = None    # seconds the previous colorize took
        self.scale, self.ox, self.oy = 1.0, 0, 0
        self.last = None
        self.brush = tk.IntVar(value=8)
        self.eraser = tk.BooleanVar(value=False)
        self.view = tk.StringVar(value="scribble")
        self.max_size = tk.StringVar(value=str(max_size) if max_size else "full")
        self.system = tk.StringVar(value="average")
        self.solver = tk.StringVar(value="direct")
        self.model = tk.StringVar(value="quadratic")
        self.huber = tk.StringVar(value="0.02")
        self.current = PALETTE[0]

        root.title("Colorize")
        self._build_ui()
        root.bind("<Control-o>", lambda e: self.open())
        root.bind("<Control-s>", lambda e: self.save())
        root.bind("<Control-z>", lambda e: self.undo_stroke())
        root.bind("<Control-r>", lambda e: self.run())
        root.bind("<Control-b>", lambda e: self.run(both=True))
        root.bind("e", lambda e: self.eraser.set(not self.eraser.get()))
        root.bind("[", lambda e: self.resize_brush(-1))
        root.bind("]", lambda e: self.resize_brush(+1))
        for i, v in enumerate(VIEWS, 1):
            root.bind(str(i), lambda e, v=v: self.show(v))

    def _build_ui(self):
        bar = tk.Frame(self.root, padx=6, pady=4)
        bar.pack(side=tk.TOP, fill=tk.X)
        tk.Button(bar, text="Open…", command=self.open).pack(side=tk.LEFT)
        tk.Button(bar, text="Save…", command=self.save).pack(side=tk.LEFT)
        tk.Label(bar, text="Max size").pack(side=tk.LEFT, padx=(8, 2))
        ttk.Combobox(bar, textvariable=self.max_size, values=SIZES, width=5,
                     state="readonly").pack(side=tk.LEFT)

        tk.Button(bar, text="Undo", command=self.undo_stroke).pack(side=tk.LEFT, padx=(12, 0))
        tk.Button(bar, text="Clear", command=self.clear).pack(side=tk.LEFT)
        tk.Label(bar, text="Brush").pack(side=tk.LEFT, padx=(12, 2))
        tk.Scale(bar, from_=1, to=MAX_BRUSH, orient=tk.HORIZONTAL, variable=self.brush,
                 length=160, showvalue=True).pack(side=tk.LEFT)
        tk.Checkbutton(bar, text="Eraser (E)", variable=self.eraser).pack(side=tk.LEFT, padx=8)

        run = tk.Frame(self.root, padx=6, pady=2)
        run.pack(side=tk.TOP, fill=tk.X)
        tk.Label(run, text="Model").pack(side=tk.LEFT, padx=(0, 2))
        ttk.Combobox(run, textvariable=self.model, values=MODELS, width=9,
                     state="readonly").pack(side=tk.LEFT)
        tk.Label(run, text="Huber").pack(side=tk.LEFT, padx=(6, 2))
        tk.Entry(run, textvariable=self.huber, width=5).pack(side=tk.LEFT)
        tk.Label(run, text="System").pack(side=tk.LEFT, padx=(8, 2))
        ttk.Combobox(run, textvariable=self.system, values=SYSTEMS, width=12,
                     state="readonly").pack(side=tk.LEFT)
        tk.Label(run, text="Solver").pack(side=tk.LEFT, padx=(8, 2))
        ttk.Combobox(run, textvariable=self.solver, values=SOLVERS, width=12,
                     state="readonly").pack(side=tk.LEFT)
        self.run_button = tk.Button(run, text="Colorize (Ctrl+R)", command=self.run)
        self.run_button.pack(side=tk.LEFT, padx=(8, 2))
        self.both_button = tk.Button(run, text="Run both (Ctrl+B)", command=lambda: self.run(both=True))
        self.both_button.pack(side=tk.LEFT, padx=2)
        tk.Button(run, text="Clear results", command=self.clear_results).pack(side=tk.LEFT, padx=(2, 8))
        self.progress = ttk.Progressbar(run, mode="indeterminate", length=120)
        self.progress.pack(side=tk.LEFT)

        pal = tk.Frame(self.root, padx=6, pady=2)
        pal.pack(side=tk.TOP, fill=tk.X)
        for c in PALETTE:
            tk.Button(pal, bg=c, activebackground=c, width=2,
                      command=lambda c=c: self.set_color(c)).pack(side=tk.LEFT, padx=1)
        tk.Button(pal, text="Custom…", command=self.pick_custom).pack(side=tk.LEFT, padx=(8, 0))
        self.swatch = tk.Label(pal, text="  current  ", relief=tk.SUNKEN)
        self.swatch.pack(side=tk.LEFT, padx=8)
        for i, v in reversed(list(enumerate(VIEWS, 1))):
            tk.Radiobutton(pal, text=f"{v.capitalize()} ({i})", value=v, variable=self.view,
                           indicatoron=False, padx=6, command=self.render).pack(side=tk.RIGHT)
        self.set_color(self.current)

        self.status = tk.Label(self.root, anchor=tk.W, padx=6)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

        self.canvas = tk.Canvas(self.root, width=1000, height=650, bg="#3a3a3a",
                                highlightthickness=0)
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas.bind("<ButtonPress-1>", self.stroke_start)
        self.canvas.bind("<B1-Motion>", self.stroke_move)
        self.canvas.bind("<ButtonRelease-1>", self.stroke_end)
        self.canvas.bind("<Button-3>", self.pick_from_image)
        self.canvas.bind("<Motion>", self.draw_cursor)
        self.canvas.bind("<Leave>", lambda e: self.canvas.delete("cursor"))
        self.canvas.bind("<MouseWheel>", lambda e: self.resize_brush(1 if e.delta > 0 else -1, e))
        self.canvas.bind("<Button-4>", lambda e: self.resize_brush(+1, e))
        self.canvas.bind("<Button-5>", lambda e: self.resize_brush(-1, e))
        self.canvas.bind("<Configure>", lambda e: self.render())
        self.set_status("Open an image to start (Ctrl+O).")

    # -- colors and brush ---------------------------------------------------

    def set_color(self, c):
        self.current = c
        self.eraser.set(False)
        r, g, b = Image.new("RGB", (1, 1), c).getpixel((0, 0))
        fg = "black" if 0.299 * r + 0.587 * g + 0.114 * b > 128 else "white"
        self.swatch.config(bg=c, fg=fg, text=f"  {c}  ")

    def pick_custom(self):
        _, hexcolor = colorchooser.askcolor(self.current, parent=self.root)
        if hexcolor:
            self.set_color(hexcolor)

    def pick_from_image(self, event):
        if self.original is None or self.view.get() in ("compare", "gallery"):
            return
        x, y = self.to_image(event.x, event.y)
        if 0 <= x < self.original.width and 0 <= y < self.original.height:
            self.set_color("#%02x%02x%02x" % self.original.getpixel((x, y)))

    def resize_brush(self, direction, event=None):
        # Steps of ~15% so both 2 px and 150 px brushes are a few clicks away.
        w = self.brush.get()
        step = max(1, round(w * 0.15))
        self.brush.set(min(MAX_BRUSH, max(1, w + direction * step)))
        if event is not None:
            self.draw_cursor(event)

    def draw_cursor(self, event):
        self.canvas.delete("cursor")
        if self.gray is None or self.view.get() != "scribble":
            return
        r = max(1, self.brush.get() * self.scale / 2)
        self.canvas.create_oval(event.x - r, event.y - r, event.x + r, event.y + r,
                                outline="#ffffff", dash=(3, 3), tags="cursor")

    # -- files --------------------------------------------------------------

    def open(self, path=None):
        path = path or filedialog.askopenfilename(
            parent=self.root, initialdir=ROOT / "data",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All", "*")])
        if not path:
            return
        img = Image.open(path).convert("RGB")
        size = None if self.max_size.get() == "full" else int(self.max_size.get())
        if size is not None and max(img.size) > size:
            img.thumbnail((size, size), Image.LANCZOS)
        rgb = to_array(img)

        self.path = Path(path)
        self.original = img
        self.is_color = bool(np.ptp(rgb, axis=-1).max() > 0)
        self.gray = to_image(luminance(rgb)).convert("RGB")
        self.color = Image.new("RGB", img.size)
        self.mask = Image.new("L", img.size, 0)
        self.result = None
        self.results = []
        self.undo.clear()
        self.edits, self.result_edits, self.last_run = 0, None, None
        self.view.set("scribble")
        self.render()

    def save(self):
        if self.gray is None:
            return
        stem = self.path.stem
        for suffix in ("_gray", "_marked", "_mask", "_colorized"):
            stem = stem.removesuffix(suffix)
        path = filedialog.asksaveasfilename(
            parent=self.root, initialdir=ROOT / "data", initialfile=f"{stem}.png",
            defaultextension=".png", title="Save as NAME.png (writes NAME_gray/_marked/_mask.png)",
            filetypes=[("PNG", "*.png")])
        if not path:
            return
        base = Path(path).with_suffix("")
        files = {f"{base}_gray.png": self.gray,
                 f"{base}_marked.png": self.marked(),
                 f"{base}_mask.png": self.mask}
        if self.result is not None:
            files[f"{base}_colorized.png"] = self.result
        if self.results:
            files[f"{base}_comparison.png"] = self.comparison_image()
        for f, img in files.items():
            img.save(f)
        rel = [Path(f).resolve().relative_to(ROOT) if Path(f).resolve().is_relative_to(ROOT)
               else Path(f) for f in files]
        cmd = (f"python -m varedit.colorization {rel[0]} {rel[1]} --mask {rel[2]} "
               f"-o outputs/{base.name}_colorized.png")
        print(cmd)
        self.set_status(f"Saved {base.name}_*.png")
        messagebox.showinfo("Saved", "Wrote:\n" + "\n".join(map(str, rel))
                            + "\n\nReproduce from the command line with:\n" + cmd,
                            parent=self.root)

    # -- colorizing ---------------------------------------------------------

    def run(self, both=False):
        if self.gray is None or self.job is not None:
            return
        mask = np.asarray(self.mask) > 0
        if not mask.any():
            messagebox.showinfo("Colorize", "Draw some scribbles first.", parent=self.root)
            return
        try:
            huber = float(self.huber.get())
        except ValueError:
            messagebox.showerror("Colorize", "Huber must be a number (0 = pure TV).", parent=self.root)
            return
        gray, marked = to_array(self.gray), to_array(self.marked())
        base = {"system": self.system.get(), "solver": self.solver.get()}
        models = ("quadratic", "tv") if both else (self.model.get(),)
        runs = [dict(base, model=m, **({"huber": huber} if m == "tv" else {})) for m in models]
        job = self.job = {"done": False, "edits": self.edits, "t0": time.perf_counter(),
                          "runs": runs, "out": [], "current": 0, "both": both}

        def work():
            # Only numpy/scipy here: Tk must be touched from the main thread.
            try:
                for k, opts in enumerate(runs):
                    job["current"] = k
                    t0 = time.perf_counter()
                    rgb = colorize(gray, marked, mask, verbose=True, **opts)
                    job["out"].append((opts, rgb, time.perf_counter() - t0))
            except Exception as e:
                job["error"] = e
            job["done"] = True

        threading.Thread(target=work, daemon=True).start()
        self.run_button.config(state=tk.DISABLED)
        self.both_button.config(state=tk.DISABLED)
        self.progress.start(15)
        self.poll()

    @staticmethod
    def describe(opts):
        if opts["model"] == "tv":
            h = opts.get("huber", 0.0)
            return "Pure TV" if h == 0 else f"Huber-TV h={h:g}"
        return f"Quadratic (paper) · {opts['system']}, {opts['solver']}"

    def poll(self):
        job = self.job
        elapsed = time.perf_counter() - job["t0"]
        if not job["done"]:
            k, n = job["current"], len(job["runs"])
            step = f" [{k + 1}/{n}]" if n > 1 else ""
            hint = f", previous run took {self.last_run:.0f}s" if self.last_run and n == 1 else ""
            self.set_status(f"Colorizing{step}: {self.describe(job['runs'][k])}… "
                            f"{elapsed:.0f}s{hint} - progress bars in the terminal")
            self.root.after(200, self.poll)
            return
        self.job = None
        self.progress.stop()
        self.run_button.config(state=tk.NORMAL)
        self.both_button.config(state=tk.NORMAL)
        if "error" in job:
            self.set_status("Colorize failed.")
            messagebox.showerror("Colorize failed", str(job["error"]), parent=self.root)
            if not job["out"]:
                return
        for opts, rgb, seconds in job["out"]:
            img = to_image(rgb)
            info = f"{seconds:.1f}s"
            if self.is_color:
                truth, pred = to_array(self.original), to_array(img)
                info = (f"PSNR {psnr(truth, pred):.2f} dB, chroma RMSE "
                        f"{chroma_rmse(truth, pred):.4f}, {seconds:.1f}s")
            self.results.append({"img": img, "label": self.describe(opts), "info": info,
                                 "edits": job["edits"]})
            del self.results[:-MAX_RESULTS]
            self.result, self.result_edits = img, job["edits"]
            self.result_info = f"{self.describe(opts)}  {info}"
            self.last_run = seconds
        if job["both"] or len(self.results) > 1:
            self.show("gallery")
        else:
            self.show("compare" if self.is_color else "result")

    def clear_results(self):
        self.results = []
        self.result = None
        self.render()

    def gallery_tiles(self):
        """(title, subtitle, image) for the Gallery: the reference, then each result."""
        first = (("Original", "ground truth", self.original) if self.is_color
                 else ("Scribbles", "input", self.marked()))
        tiles = [first]
        for r in self.results:
            sub = r["info"] + ("  (old scribbles)" if r["edits"] != self.edits else "")
            tiles.append((r["label"], sub, r["img"]))
        return tiles

    @staticmethod
    def grid_layout(n, w, h, cw, ch, pad=8, label_h=34):
        """Columns, rows and tile scale that show n images of size w x h largest."""
        best = (1, n, 0.0)
        for cols in range(1, n + 1):
            rows = -(-n // cols)
            scale = min((cw - pad * (cols + 1)) / (cols * w), (ch - pad * (rows + 1) - label_h * rows) / (rows * h))
            if scale > best[2]:
                best = (cols, rows, scale)
        return best

    def comparison_image(self):
        """The Gallery rendered into one PIL image with labels."""
        tiles = self.gallery_tiles()
        w, h = self.gray.size
        cols = min(len(tiles), 3)
        rows = -(-len(tiles) // cols)
        pad, label_h = 12, 40
        sheet = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * (h + label_h) + (rows + 1) * pad), "white")
        draw = ImageDraw.Draw(sheet)
        for k, (title, sub, img) in enumerate(tiles):
            x = pad + (k % cols) * (w + pad)
            y = pad + (k // cols) * (h + label_h + pad)
            draw.text((x, y), title, fill=(20, 20, 20))
            draw.text((x, y + 16), sub, fill=(110, 110, 110))
            sheet.paste(img.resize((w, h)), (x, y + label_h))
        return sheet

    # -- drawing ------------------------------------------------------------

    def marked(self):
        return Image.composite(self.color, self.gray, self.mask)

    def to_image(self, cx, cy):
        return int((cx - self.ox) / self.scale), int((cy - self.oy) / self.scale)

    def changed(self):
        self.undo.append((self.color.copy(), self.mask.copy()))
        del self.undo[:-MAX_UNDO]
        self.edits += 1

    def stroke_start(self, event):
        if self.gray is None:
            return
        if self.view.get() != "scribble":
            self.set_status("Switch to the Scribble view (1) to draw.")
            return
        self.changed()
        self.last = (event.x, event.y)
        self.stroke_move(event)

    def stroke_move(self, event):
        self.draw_cursor(event)
        if self.last is None:
            return
        p0, p1 = self.to_image(*self.last), self.to_image(event.x, event.y)
        w = self.brush.get()
        erase = self.eraser.get()
        layers = [(self.mask, 0)] if erase else [(self.mask, 255), (self.color, self.current)]
        for layer, fill in layers:
            draw = ImageDraw.Draw(layer)
            draw.line([p0, p1], fill=fill, width=w)
            r = w / 2
            for x, y in (p0, p1):
                draw.ellipse([x - r + 0.5, y - r + 0.5, x + r - 0.5, y + r - 0.5], fill=fill)
        # Cheap feedback while dragging; the exact pixels show on release.
        self.canvas.create_line(*self.last, event.x, event.y, tags="preview",
                                fill="#888888" if erase else self.current,
                                width=max(1, w * self.scale), capstyle=tk.ROUND)
        self.canvas.tag_raise("cursor")
        self.last = (event.x, event.y)

    def stroke_end(self, event):
        if self.last is None:
            return
        self.last = None
        self.render()

    def undo_stroke(self):
        if self.undo:
            self.color, self.mask = self.undo.pop()
            self.edits += 1
            self.render()

    def clear(self):
        if self.gray is None:
            return
        self.changed()
        self.mask = Image.new("L", self.gray.size, 0)
        self.render()

    # -- display ------------------------------------------------------------

    def show(self, view):
        self.view.set(view)
        self.render()

    def render(self):
        self.canvas.delete("all")
        if self.gray is None:
            return
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        w, h = self.gray.size
        view = self.view.get()
        placeholder = Image.new("RGB", (w, h), "#3a3a3a")
        result = self.result if self.result is not None else placeholder

        if view == "gallery":
            tiles = self.gallery_tiles()
            cols, rows, scale = self.grid_layout(len(tiles), w, h, cw, ch)
            dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
            pad, label_h = 8, 34
            x0 = (cw - cols * dw - (cols - 1) * pad) // 2
            y0 = (ch - rows * (dh + label_h) - (rows - 1) * pad) // 2
            self.photos = []
            for k, (title, sub, img) in enumerate(tiles):
                x = x0 + (k % cols) * (dw + pad)
                y = y0 + (k // cols) * (dh + label_h + pad)
                self.canvas.create_text(x, y + 2, anchor=tk.NW, text=title, fill="#ffffff",
                                        font=("TkDefaultFont", 10, "bold"))
                self.canvas.create_text(x, y + 18, anchor=tk.NW, text=sub, fill="#bbbbbb",
                                        font=("TkDefaultFont", 9))
                self.photos.append(ImageTk.PhotoImage(img.resize((dw, dh), Image.LANCZOS)))
                self.canvas.create_image(x, y + label_h, anchor=tk.NW, image=self.photos[-1])
            if not self.results:
                self.canvas.create_text(cw / 2, ch - 20, fill="#dddddd",
                                        text="No results yet - Colorize (Ctrl+R) or Run both (Ctrl+B)")
        elif view == "compare":
            # Side by side or stacked, whichever shows the images larger.
            side = min(cw / (2 * w), ch / h)
            stacked = min(cw / w, ch / (2 * h))
            scale = max(side, stacked)
            dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
            if side >= stacked:
                gap = (cw - 2 * dw) // 3
                spots = [(gap, (ch - dh) // 2), (2 * gap + dw, (ch - dh) // 2)]
            else:
                gap = (ch - 2 * dh) // 3
                spots = [((cw - dw) // 2, gap), ((cw - dw) // 2, 2 * gap + dh)]
            self.photos = []
            for (x, y), img, label in zip(spots, (self.original, result),
                                          ("Original", "Result")):
                self.photos.append(ImageTk.PhotoImage(img.resize((dw, dh), Image.LANCZOS)))
                self.canvas.create_image(x, y, anchor=tk.NW, image=self.photos[-1])
                self.canvas.create_text(x + 6, y + 6, anchor=tk.NW, text=label,
                                        fill="#ffffff", font=("TkDefaultFont", 11, "bold"))
        else:
            img = {"scribble": self.marked(), "result": result,
                   "original": self.original}[view]
            self.scale = min(cw / w, ch / h)
            dw, dh = max(1, round(w * self.scale)), max(1, round(h * self.scale))
            self.ox, self.oy = (cw - dw) // 2, (ch - dh) // 2
            # Nearest neighbor for scribbles so the exact pixels are visible.
            resample = Image.NEAREST if view == "scribble" else Image.LANCZOS
            self.photos = [ImageTk.PhotoImage(img.resize((dw, dh), resample))]
            self.canvas.create_image(self.ox, self.oy, anchor=tk.NW, image=self.photos[0])

        if self.result is None and view in ("result", "compare"):
            self.canvas.create_text(cw * (0.75 if view == "compare" else 0.5), ch / 2,
                                    text="No result yet - Colorize (Ctrl+R)",
                                    fill="#dddddd")
        self.update_status()

    def update_status(self):
        if self.job is not None:
            return
        w, h = self.gray.size
        n = int(np.count_nonzero(np.asarray(self.mask)))
        text = f"{self.path.name}  {w}×{h}  {n} scribbled pixels"
        if self.result is not None:
            text += f"  |  result: {self.result_info}"
            if self.result_edits != self.edits:
                text += "  (scribbles changed since)"
        self.set_status(text)

    def set_status(self, text):
        self.status.config(text=text)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", nargs="?", help="image to open")
    p.add_argument("--max-size", type=int, default=800,
                   help="downscale on open to this longest side (0: full size)")
    args = p.parse_args()

    root = tk.Tk()
    app = ScribbleApp(root, args.max_size or None)
    if args.image:
        root.update_idletasks()
        app.open(args.image)
    root.mainloop()


if __name__ == "__main__":
    main()
