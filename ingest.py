#!/usr/bin/env python3
#!/usr/bin/env python3
"""
NNML Data Ingestion (Bronze layer) — v3.1

Description:
------------
Ingests local datasets into the bronze layer for the Kenai NNML project.
Supports ingestion from a locally downloaded ZIP archive and automatically
extracts, validates, and logs metadata for each dataset.

The script will:
- Extract the ZIP to bronze/<label>/, removing any top-level folder
- Compute SHA-256 checksums for each file
- Generate a consolidated log file at bronze/log.csv
- Require ffprobe to collect video metadata (script will abort if missing)

Installing ffprobe:
-------------------
ffprobe is part of the FFmpeg suite and must be installed for the ingestion
script to run. Use one of the following installation methods:

• macOS (Homebrew):
    $ brew install ffmpeg

• Ubuntu/Debian Linux:
    $ sudo apt update && sudo apt install ffmpeg

• Windows (via Chocolatey):
    > choco install ffmpeg

Verify installation:
    $ ffprobe -version

Environment Setup:
------------------
It is recommended to run this script inside a dedicated Python virtual
environment. You do NOT need a separate requirements.txt file; instead,
install dependencies directly.

1. Create and activate a virtual environment:
   $ python3 -m venv venv
   $ source venv/bin/activate

2. Install dependencies:
   (venv) $ pip install requests>=2.31.0 pandas>=2.0.0 pyarrow>=12.0.0

3. Run the ingestion script from within the environment.

Example Usage:
--------------
(venv) $ ./ingest.py \
    --label KBB_01 \                        # Names the dataset directory
    --local-zip ~/Downloads/KBB_01.zip \    # Path to local ZIP file
    --project-root ~/kenai/data             # Path to data root (bronze/silver/gold)

Optional Arguments:
-------------------
--config path/to/config.yaml           # Custom YAML config file
--ffprobe-path /usr/local/bin/ffprobe  # Override default ffprobe path

Notes:
------
- Ensure the bronze/ directory exists before running.
- The script will append new entries to bronze/log.csv.
- Run `deactivate` when finished to exit the virtual environment.
"""


from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import uuid
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, List
from urllib.parse import urlparse

import requests

# -------- Config --------
DEFAULT_CONFIG = {
    "project_root": "/homescratch/nnml",
    "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X) AppleWebKit/537.36 (KHTML, like Gecko) Chrome Safari",
    "timeout_sec": 120,
    "chunk_size": 1_048_576,  # 1 MiB
    "ffprobe_path": "ffprobe",
}


# -------- Utilities --------
def now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def checksum_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ffprobe_metadata(ffprobe_path: str, path: Path) -> Dict:
    try:
        cmd = [
            ffprobe_path,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-print_format",
            "json",
            str(path),
        ]
        res = subprocess.run(
            cmd, capture_output=True, text=True, check=True, timeout=120
        )
        return json.loads(res.stdout or "{}")
    except Exception as e:
        return {"error": f"ffprobe_failed: {e.__class__.__name__}: {e}"}


def parse_video_fields(meta: Dict) -> Dict:
    out = {}
    try:
        fmt = meta.get("format", {})
        out["duration_sec"] = (
            float(fmt.get("duration")) if fmt.get("duration") else None
        )
        out["size_bytes"] = int(fmt.get("size")) if fmt.get("size") else None
        vstreams = [
            s for s in meta.get("streams", []) if s.get("codec_type") == "video"
        ]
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
        "dl.boxcloud.com" in host_lower
        or path_lower.endswith("/content")
        or "download=1" in (u.query or "").lower()
    )
    if already_direct:
        return shared_url
    return shared_url + ("&download=1" if "?" in shared_url else "?download=1")


def stream_download(
    url: str,
    dest: Path,
    headers: Optional[Dict] = None,
    chunk_size: int = 1_048_576,
    timeout: int = 120,
) -> Dict[str, str]:
    with requests.get(
        url, stream=True, headers=headers, timeout=timeout, allow_redirects=True
    ) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
        return {k.lower(): v for k, v in r.headers.items()}


def extract_all(zippath: Path, outdir: Path) -> List[Path]:
    """Extract ZIP contents, stripping the top-level folder if it exists."""
    files: List[Path] = []
    with zipfile.ZipFile(zippath, "r") as z:
        members = [
            m
            for m in z.namelist()
            if not m.endswith("/") and not m.startswith("__MACOSX/")
        ]

        # Check if all files share a common top-level directory
        if members:
            first_parts = members[0].split("/")[0]
            all_same_root = all(m.startswith(first_parts + "/") for m in members)
            strip_prefix = first_parts + "/" if all_same_root else ""
        else:
            strip_prefix = ""

        for member in members:
            # Strip the common prefix
            relative_path = member[len(strip_prefix) :] if strip_prefix else member
            if not relative_path:  # Skip if nothing left after stripping
                continue

            target = outdir / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            files.append(target)
    return files


def append_to_csv_log(log_path: Path, row: Dict):
    """Append a row to the shared CSV log. Creates header if file doesn't exist."""
    import csv

    fieldnames = [
        "ts_utc",
        "load_timestamp",
        "load_process_id",
        "dataset_label",
        "source_url",
        "local_relpath",
        "sha256",
        "size_bytes",
        "duration_sec",
        "codec",
        "width",
        "height",
        "fps",
        "status",
        "note",
    ]

    file_exists = log_path.exists()
    with log_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in fieldnames})


def ingest_shared_folder(
    shared_url: str, dataset_label: str, cfg: Dict, local_zip: str | None = None
):
    process_id = str(uuid.uuid4())  # Unique ID for this run
    process_start = now_iso()

    project_root = Path(cfg["project_root"]).expanduser()
    bronze_root = project_root / "bronze"

    # Verify bronze folder exists
    if not bronze_root.exists():
        print(f"[FATAL] Bronze folder does not exist: {bronze_root}", file=sys.stderr)
        print(
            f"[FATAL] Please create it first: mkdir -p {bronze_root}", file=sys.stderr
        )
        return 2

    # Verify ffprobe exists
    ffprobe_path = cfg.get("ffprobe_path", "ffprobe")
    if shutil.which(ffprobe_path) is None and not Path(ffprobe_path).exists():
        print(f"[FATAL] ffprobe not found at '{ffprobe_path}'", file=sys.stderr)
        print(f"[FATAL] Install ffprobe or set --ffprobe-path", file=sys.stderr)
        return 2

    # Setup paths
    label_dir = bronze_root / dataset_label
    label_dir.mkdir(parents=True, exist_ok=True)
    log_csv = bronze_root / "log.csv"

    headers = {"User-Agent": cfg.get("user_agent", DEFAULT_CONFIG["user_agent"])}
    dl_url = box_shared_folder_zip(shared_url) if shared_url else ""

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tmpzip = bronze_root / f"_tmp_{dataset_label}_{ts}.zip"

    # --- Choose source of ZIP ---
    if local_zip:
        tmpzip = Path(local_zip).expanduser().resolve()
        if not tmpzip.exists():
            print(f"[FATAL] --local-zip not found: {tmpzip}", file=sys.stderr)
            return 2
        print(f"[INFO] Using local ZIP: {tmpzip}")
        resp_headers = {}
    else:
        if not shared_url:
            print(
                f"[FATAL] Either --shared-url or --local-zip must be provided",
                file=sys.stderr,
            )
            return 2
        print(f"[INFO] Downloading folder zip for {dataset_label} ...")
        try:
            resp_headers = stream_download(
                dl_url,
                tmpzip,
                headers=headers,
                chunk_size=cfg.get("chunk_size", 1_048_576),
                timeout=cfg.get("timeout_sec", 120),
            )
            print(f"[OK] Zip saved: {tmpzip}")
        except Exception as e:
            print(f"[FATAL] Download failed: {e}", file=sys.stderr)
            return 2

    # --- Validate ZIP ---
    with tmpzip.open("rb") as f:
        magic = f.read(4)
    if magic not in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
        print(f"[FATAL] {tmpzip} is not a valid ZIP (magic={magic!r})", file=sys.stderr)
        return 2

    # --- Extract ---
    extracted = extract_all(tmpzip, label_dir)
    print(f"[OK] Extracted {len(extracted)} files to {label_dir}")

    # --- Metadata + log ---
    had_ffprobe_errors = False
    for f in extracted:
        sha = checksum_sha256(f)
        meta = ffprobe_metadata(ffprobe_path, f)
        fields = parse_video_fields(meta)

        has_error = "error" in meta
        if has_error:
            had_ffprobe_errors = True

        row = {
            "ts_utc": now_iso(),
            "load_timestamp": process_start,
            "load_process_id": process_id,
            "dataset_label": dataset_label,
            "source_url": shared_url or str(tmpzip),
            "local_relpath": str(f.relative_to(project_root)),
            "sha256": sha,
            "size_bytes": fields.get("size_bytes") or f.stat().st_size,
            "duration_sec": fields.get("duration_sec"),
            "codec": fields.get("codec"),
            "width": fields.get("width"),
            "height": fields.get("height"),
            "fps": fields.get("fps"),
            "status": "ok" if not has_error else "ffprobe_error",
            "note": "" if not has_error else meta.get("error"),
        }
        append_to_csv_log(log_csv, row)

    print(f"[OK] Logged {len(extracted)} rows to {log_csv}")

    # Cleanup temp zip if we downloaded it
    if not local_zip and tmpzip.exists() and tmpzip.name.startswith("_tmp_"):
        tmpzip.unlink()

    if had_ffprobe_errors:
        print(
            f"[FAIL] One or more files failed ffprobe. See log: {log_csv}",
            file=sys.stderr,
        )
        return 1

    print(f"[DONE] Bronze ingestion complete for {dataset_label}")
    return 0


def load_config(path: Optional[str]) -> Dict:
    cfg = DEFAULT_CONFIG.copy()
    if path:
        try:
            import yaml

            with open(path, "r") as f:
                user_cfg = yaml.safe_load(f) or {}
            cfg.update(user_cfg)
        except ImportError:
            print("[WARN] PyYAML not installed, ignoring --config", file=sys.stderr)
    return cfg


def main():
    ap = argparse.ArgumentParser(description="NNML Bronze Ingestion v2")
    ap.add_argument(
        "--config", type=str, help="Path to YAML config (optional)", default=None
    )
    ap.add_argument(
        "--shared-url",
        type=str,
        default="",
        help="Box shared folder URL (optional if using --local-zip)",
    )
    ap.add_argument(
        "--label", type=str, required=True, help="Dataset label (e.g. KBB_01)"
    )
    ap.add_argument(
        "--local-zip",
        type=str,
        help="Path to already-downloaded ZIP (skip network download)",
    )
    ap.add_argument(
        "--project-root",
        type=str,
        help="Project root path (default: /homescratch/nnml)",
    )
    ap.add_argument("--ffprobe-path", type=str, help="Path to ffprobe executable")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.project_root:
        cfg["project_root"] = args.project_root
    if args.ffprobe_path:
        cfg["ffprobe_path"] = args.ffprobe_path

    exit_code = ingest_shared_folder(
        args.shared_url, args.label, cfg, local_zip=args.local_zip
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
