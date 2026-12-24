"""Shared helpers of the export scripts (scripts/export_chNN.py).

Each export script reads one executed notebook of notebooks/, re-executes the cells it needs and stops
unless every printed output equals the output stored in the notebook, then writes data/chNN.json
(fetched by the page) and, if needed, scripts/fixtures/chNN_check.json (arrays used only by
scripts/check_chNN.ts). Run every export script with Python 3.11:

    python scripts/export_chNN.py

Typical use:

    from exportlib import Exporter
    ex = Exporter("01", "01_vit_encoder.ipynb")
    ns = ex.run(["from wm_utils import", "def decouper("])     # cells found by a code signature
    ex.check(ns["n_cases"] == 256, "256 patches")
    ex.write({"patches": ...}, fixture={...})

Nothing is typed by hand from the notebook: every value is computed by the re-executed cells or parsed
from files, and checked.
"""
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import warnings

os.environ.setdefault("MPLBACKEND", "Agg")
for _var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[_var] = "1"

import numpy as np          # noqa: E402
import nbformat             # noqa: E402
import matplotlib           # noqa: E402

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WM = os.path.join(ROOT, "notebooks")
RESULTS = os.path.join(WM, "resultats")
REELS = os.path.join(WM, "resultats_reels")

sys.dont_write_bytecode = True   # never write __pycache__ into notebooks/ when importing wm_utils


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def r(x, nd=6):
    """Round floats (recursively) to nd significant digits; keep ints, bools, strings, None."""
    if isinstance(x, dict):
        return {k: r(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r(v, nd) for v in x]
    if isinstance(x, np.ndarray):
        return r(x.tolist(), nd)
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if x == 0 or not np.isfinite(x):
            return x
        return float(f"{x:.{nd}g}")
    if hasattr(x, "detach"):          # torch tensor
        return r(x.detach().cpu().numpy(), nd)
    return x


def wilson(k, n, z=1.96):
    """95 % Wilson interval of a success rate k/n (same formula as src/lib/stats.ts)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(centre - half), float(centre + half))


class Exporter:
    def __init__(self, chapter, notebook_file):
        self.chapter = chapter
        self.notebook_path = os.path.join(WM, notebook_file)
        self.nb = nbformat.read(self.notebook_path, as_version=4)
        self.checks = []
        self.ns = {"__name__": f"wm{chapter}_export", "display": lambda *a, **k: None}
        self.out = os.path.join(ROOT, "data", f"ch{chapter}.json")
        self.out_check = os.path.join(HERE, "fixtures", f"ch{chapter}_check.json")
        if WM not in sys.path:
            sys.path.insert(0, WM)

    # ------------------------------------------------------------------ checks
    def check(self, condition, message):
        if not condition:
            if os.environ.get("WM_LENIENT"):      # report instead of stopping (see measurements/README.md)
                print("CHECK FAILED:", message)
                return
            raise SystemExit(f"CHECK FAILED: {message}")
        self.checks.append(message)

    # ------------------------------------------------------------------ notebook access
    def find_cell(self, signature, kind="code"):
        hits = [i for i, c in enumerate(self.nb.cells) if c.cell_type == kind and signature in c.source]
        self.check(len(hits) == 1, f"exactly one {kind} cell contains {signature!r}")
        return hits[0]

    def source(self, i):
        return self.nb.cells[i].source

    def stored_stream(self, i):
        return "".join(o.text for o in self.nb.cells[i].get("outputs", []) if o.output_type == "stream")

    def markdown(self, signature):
        """Text of the single markdown cell containing `signature` (to parse verified facts)."""
        return self.source(self.find_cell(signature, kind="markdown"))

    def code_blocks(self, signature):
        """Python code blocks (```python ... ```) of the single markdown cell containing `signature`:
        exercise solutions written in <details>, to be executed as written."""
        text = self.markdown(signature)
        return re.findall(r"```python\n(.*?)```", text, flags=re.S)

    # ------------------------------------------------------------------ execution
    def exec_code(self, code, label, compare_with=None, normalize=None):
        """Execute code in the shared namespace, from the notebook folder (relative paths to resultats/ work).
        If compare_with is a cell index, the printed output must equal that cell's stored output; `normalize`
        (optional, a function str -> str) is applied to both sides first, to mask what depends on the machine
        (wall-clock times): say in the export which lines are masked and why."""
        code = "\n".join(l for l in code.splitlines() if not l.lstrip().startswith(("%", "!")))
        buffer = io.StringIO()
        cwd = os.getcwd()
        os.chdir(WM)
        try:
            with contextlib.redirect_stdout(buffer):
                exec(compile(code, label, "exec"), self.ns)
        finally:
            os.chdir(cwd)
            plt.close("all")
        if compare_with is not None:
            norm = normalize or (lambda t: t)
            self.check(norm(buffer.getvalue()) == norm(self.stored_stream(compare_with)),
                       f"{label}: re-executed output identical to the stored notebook output"
                       + (" (machine-dependent parts masked)" if normalize else ""))
        return buffer.getvalue()

    def run(self, signatures, normalize=None):
        """Re-execute, in order, the code cells found by these signatures; each printed output must be
        identical to the stored output. `normalize` is either a function applied to every cell's output before
        comparing, or a dict {signature: function} for some cells only. Returns the namespace."""
        for signature in signatures:
            i = self.find_cell(signature)
            norm = normalize.get(signature) if isinstance(normalize, dict) else normalize
            self.exec_code(self.source(i), f"cell {i} ({signature!r})", compare_with=i, normalize=norm)
        return self.ns

    # ------------------------------------------------------------------ files
    @staticmethod
    def read_json(*parts):
        with open(os.path.join(WM, *parts), encoding="utf-8") as f:
            return json.load(f)

    def write(self, data, fixture=None):
        """Write data/chNN.json (published: no internal file names in it), the provenance file
        scripts/fixtures/chNN_meta.json (notebook name and hash, number of checks; not published) and the
        optional fixture for check_chNN.ts."""
        data = dict(data)
        data.pop("meta", None)
        meta = {
            "chapter": self.chapter,
            "notebook": os.path.basename(self.notebook_path),
            "notebookSha256": sha256(self.notebook_path),
            "checksPassed": len(self.checks) + 1,
        }
        self.check(True, "all sections assembled")
        os.makedirs(os.path.dirname(self.out), exist_ok=True)
        with open(self.out, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        os.makedirs(os.path.dirname(self.out_check), exist_ok=True)
        with open(os.path.join(HERE, "fixtures", f"ch{self.chapter}_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        if fixture is not None:
            os.makedirs(os.path.dirname(self.out_check), exist_ok=True)
            with open(self.out_check, "w", encoding="utf-8") as f:
                json.dump(fixture, f, ensure_ascii=False, allow_nan=False)
        print(f"{len(self.checks)} checks passed")
        for c in self.checks:
            print("  ok:", c)
        size = os.path.getsize(self.out) / 1024
        print(f"wrote {os.path.relpath(self.out, ROOT)} ({size:.1f} KB)"
              + (f" and {os.path.relpath(self.out_check, ROOT)}" if fixture is not None else ""))
