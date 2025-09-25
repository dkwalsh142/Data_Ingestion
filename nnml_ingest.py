#!/usr/bin/env python3
"""
NNML Data Ingestion (Bronze layer) — v2
- Supports two download modes:
  (A) Public Box folder via ?download=1 (best-effort)
  (B) --local-zip: use a ZIP you downloaded in your browser
- Extracts zip to bronze/<label>/
- Computes SHA-256 checksums
- Attempts to collect video metadata via ffprobe (optional)
- Logs rows to SQLite and writes CSV/Parquet snapshots
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, List
from urllib.parse import urlparse, parse_qs

import pandas as pd
import requests

# -------- Config --------
DEFAULT_CONFIG = {
    "project_root": "/homescratch/nnml",
    "layers": ["bronze", "silver", "gold"],
    "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X) AppleWebKit/537.36 (KHTML, like Gecko) Chrome Safari",
    "timeout_sec": 120,
    "chunk_size": 1_048_576,  # 1 MiB
    "ffprobe_path": "ffprobe",
}

# -------- Utilities --------
def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

def ensure_dirs(project_root: Path):
    for p in ["bronze", "silver", "gold", "_logs"]:
        (project_root / p).mkdir(parents=True, exist_ok=True)

def checksum_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def ffprobe_metadata(ffprobe_path: str, path: Path) -> Dict:
    try:
        cmd = [ffprobe_path, "-v", "error", "-show_format", "-show_streams", "-print_format", "json", str(path)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
        return json.loads(res.stdout or "{}")
    except Exception as e:
        return {"error": f"ffprobe_failed: {e.__class__.__name__}: {e}"}

def parse_video_fields(meta: Dict) -> Dict:
    out = {}
    try:
        fmt = meta.get("format", {})
        out["duration_sec"] = float(fmt.get("duration")) if fmt.get("duration") else None
        out["size_bytes"] = int(fmt.get("size")) if fmt.get("size") else None
        vstreams = [s for s in meta.get("streams", []) if s.get("codec_type") == "video"]
        if vstreams:
            vs = vstreams[0]
            out["codec"] = vs.get("codec_name")
            out["width"] = vs.get("width")
            out["height"] = vs.get("height")
            r = vs.get("r_frame_rate")
            if r and "/" in r:
                try:
                    num, den = r.split("/")
                    out["fps"] = float(num) / float(den)
                except Exception:
                    out["fps"] = None
            else:
                out["fps"] = None
    except Exception:
        pass
    return out

def box_shared_folder_zip(shared_url: str) -> str:
    u = urlparse(shared_url)
    path_lower = (u.path or "").lower()
    host_lower = (u.netloc or "").lower()
    already_direct = (
        "dl.boxcloud.com" in host_lower or
        path_lower.endswith("/content") or
        "download=1" in (u.query or "").lower()
    )
    if already_direct:
        return shared_url
    return shared_url + ("&download=1" if "?" in shared_url else "?download=1")

def stream_download(url: str, dest: Path, headers: Optional[Dict] = None,
                    chunk_size: int = 1_048_576, timeout: int = 120) -> Dict[str, str]:
    with requests.get(url, stream=True, headers=headers, timeout=timeout, allow_redirects=True) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
        return {k.lower(): v for k, v in r.headers.items()}

def extract_all(zippath: Path, outdir: Path) -> List[Path]:
    files: List[Path] = []
    with zipfile.ZipFile(zippath, "r") as z:
        for member in z.namelist():
            if member.endswith("/") or member.startswith("__MACOSX/"):
                continue
            target = outdir / member
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            files.append(target)
    return files

def init_sqlite(dbpath: Path):
    conn = sqlite3.connect(str(dbpath))
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS bronze_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts_utc TEXT,
        dataset_label TEXT,
        source_url TEXT,
        local_relpath TEXT,
        sha256 TEXT,
        size_bytes INTEGER,
        duration_sec REAL,
        codec TEXT,
        width INTEGER,
        height INTEGER,
        fps REAL,
        status TEXT,
        note TEXT
    )
    """)
    conn.commit()
    return conn

def upsert_row(conn, row: Dict):
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO bronze_log
        (ts_utc, dataset_label, source_url, local_relpath, sha256, size_bytes, duration_sec, codec,
         width, height, fps, status, note)
        VALUES (:ts_utc, :dataset_label, :source_url, :local_relpath, :sha256, :size_bytes, :duration_sec,
                :codec, :width, :height, :fps, :status, :note)
    """, row)
    conn.commit()

def ingest_shared_folder(shared_url: str, dataset_label: str, cfg: Dict, local_zip: str | None = None):
    project_root = Path(cfg["project_root"]).expanduser()
    ensure_dirs(project_root)

    bronze_root = project_root / "bronze" / dataset_label
    bronze_root.mkdir(parents=True, exist_ok=True)
    logs_root = project_root / "_logs"
    db = logs_root / "bronze_catalog.sqlite"
    conn = init_sqlite(db)

    headers = {"User-Agent": cfg.get("user_agent", DEFAULT_CONFIG["user_agent"])}
    dl_url = box_shared_folder_zip(shared_url)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tmpzip = logs_root / f"{dataset_label}_{ts}.zip"

    row_base = {
        "ts_utc": now_iso(),
        "dataset_label": dataset_label,
        "source_url": shared_url,
        "local_relpath": "",
        "sha256": None,
        "size_bytes": None,
        "duration_sec": None,
        "codec": None,
        "width": None,
        "height": None,
        "fps": None,
        "status": "started",
        "note": "",
    }

    # --- Choose source of ZIP ---
    if local_zip:
        tmpzip = Path(local_zip).expanduser().resolve()
        if not tmpzip.exists():
            raise FileNotFoundError(f"--local-zip not found: {tmpzip}")
        print(f"[INFO] Using local ZIP: {tmpzip}")
        resp_headers = {}
    else:
        print(f"[INFO] Downloading folder zip for {dataset_label} ...")
        resp_headers = stream_download(dl_url, tmpzip, headers=headers,
                                       chunk_size=cfg.get("chunk_size", 1_048_576),
                                       timeout=cfg.get("timeout_sec", 120))
        print(f"[OK] Zip saved: {tmpzip}")

    # --- Validate ZIP ---
    with tmpzip.open("rb") as f:
        magic = f.read(4)
    if magic not in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
        raise RuntimeError(f"{tmpzip} is not a valid ZIP (magic={magic!r})")

    # --- Extract ---
    extracted = extract_all(tmpzip, bronze_root)
    print(f"[OK] Extracted {len(extracted)} files to {bronze_root}")

    # --- Metadata + log ---
    records = []
    for f in extracted:
        sha = checksum_sha256(f)
        meta = ffprobe_metadata(cfg.get("ffprobe_path", "ffprobe"), f)
        fields = parse_video_fields(meta)

        row = {
            **row_base,
            "local_relpath": str(f.relative_to(project_root)),
            "sha256": sha,
            "size_bytes": fields.get("size_bytes") or f.stat().st_size,
            "duration_sec": fields.get("duration_sec"),
            "codec": fields.get("codec"),
            "width": fields.get("width"),
            "height": fields.get("height"),
            "fps": fields.get("fps"),
            "status": "ok" if "error" not in meta else "ffprobe_error",
            "note": "" if "error" not in meta else meta.get("error"),
        }
        upsert_row(conn, row)
        records.append(row)

    # --- Snapshots ---
    df = pd.DataFrame(records)
    csv_path = logs_root / f"bronze_log_{dataset_label}_{ts}.csv"
    pq_path = logs_root / f"bronze_log_{dataset_label}_{ts}.parquet"
    df.to_csv(csv_path, index=False)
    try:
        df.to_parquet(pq_path, index=False)
    except Exception:
        pass

    print(f"[OK] Logged {len(df)} rows")
    print(f"CSV: {csv_path}")
    if pq_path.exists():
        print(f"Parquet: {pq_path}")
    print(f"[DONE] Bronze ingestion complete for {dataset_label}")

def load_config(path: Optional[str]) -> Dict:
    cfg = DEFAULT_CONFIG.copy()
    if path:
        import yaml
        with open(path, "r") as f:
            user_cfg = yaml.safe_load(f) or {}
        cfg.update(user_cfg)
    return cfg

def main():
    ap = argparse.ArgumentParser(description="NNML Bronze Ingestion v2")
    ap.add_argument("--config", type=str, help="Path to YAML config", default=None)
    ap.add_argument("--shared-url", type=str, required=True, help="Box shared folder URL (ignored if --local-zip is used)")
    ap.add_argument("--label", type=str, required=True, help="Dataset label (e.g. bear_1)")
    ap.add_argument("--local-zip", type=str, help="Path to already-downloaded ZIP (skip network download)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ingest_shared_folder(args.shared_url, args.label, cfg, local_zip=args.local_zip)

if __name__ == "__main__":
    main()
