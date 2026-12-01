"""Shared helpers for the ESCAPE-NA1 HT project scripts: folders, settings, file copies and tables.

The three folders sit side by side (E:\\ on the office PC). Override with environment variables if not:
    ESCAPE-NA1 CURATED      source, only ever read                   ESCAPE_CURATED
    ESCAPE-NA1 HT PROJECT   project data: 01 - Cases ... 05          ESCAPE_PROJECT
    ESCAPE-NA1 HT CODE      this code
"""
import configparser
import csv
import hashlib
import io
import os
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent
CURATED_ROOT = Path(os.environ.get("ESCAPE_CURATED", CODE_ROOT.parent / "ESCAPE-NA1 CURATED")).resolve()
PROJECT_ROOT = Path(os.environ.get("ESCAPE_PROJECT", CODE_ROOT.parent / "ESCAPE-NA1 HT PROJECT")).resolve()

CASES_DIR = PROJECT_ROOT / "01 - Cases"
TABLES_DIR = PROJECT_ROOT / "02 - Tables"
SPLITS_DIR = PROJECT_ROOT / "03 - Splits"
NNUNET_DIR = PROJECT_ROOT / "04 - nnU-Net Inputs"
RESULTS_DIR = PROJECT_ROOT / "05 - Results"
CASES_CSV = TABLES_DIR / "Cases.csv"
FOLDS_CSV = SPLITS_DIR / "Folds.csv"

# The code's own folders (repository layout). Steps load each other by file name, wherever they sit.
STEP_DIRS = ("preprocessing", "src", "studies", "paper")


def step_path(filename):
    """Path of another step's script, found by its file name anywhere in the step folders."""
    hits = [p for d in STEP_DIRS for p in (CODE_ROOT / d).rglob(filename)]
    if len(hits) != 1:
        raise FileNotFoundError(f"{filename}: found {len(hits)} copies in {', '.join(STEP_DIRS)}")
    return hits[0]


def step_scripts():
    """The pipeline's own .py files (not tests, nnU-Net add-ons or third-party code), for the code fingerprint."""
    return [p for d in STEP_DIRS for p in (CODE_ROOT / d).rglob("*.py")
            if not {"tests", "nnunet", "__pycache__"} & set(p.relative_to(CODE_ROOT).parts)]


def load_config(name="study"):
    """Read config/<name>.ini (plain text with comments; standard library only)."""
    path = CODE_ROOT / "config" / f"{name}.ini"
    cfg = configparser.ConfigParser(inline_comment_prefixes=("#",))
    if not cfg.read(path, encoding="utf-8"):
        sys.exit(f"Settings file not found: {path}")
    return cfg


def numbers(text):
    """'-20, 120' -> [-20.0, 120.0]"""
    return [float(x) for x in text.split(",")]


def guard_write(path):
    """Every write goes through here: only the project folder may be written, never CURATED."""
    p = Path(path).resolve()
    if p != PROJECT_ROOT and PROJECT_ROOT not in p.parents:
        raise RuntimeError(f"Refusing to write outside the project folder: {p}")
    return p


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def copy_with_md5(src, dst, chunk=1 << 20):
    """Copy src to dst byte for byte, read the copy back and compare MD5s. Returns the MD5."""
    dst = guard_write(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.md5()
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        for block in iter(lambda: fi.read(chunk), b""):
            h.update(block)
            fo.write(block)
    if md5_file(dst) != h.hexdigest():
        raise IOError(f"Copy check failed (MD5 differs): {dst}")
    return h.hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def csv_text(rows, columns):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: "" if r.get(k) is None else r[k] for k in columns})
    return buf.getvalue()


def write_text(path, text):
    p = guard_write(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return p


def write_csv(path, rows, columns):
    return write_text(path, csv_text(rows, columns))
