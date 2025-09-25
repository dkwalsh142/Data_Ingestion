# NNML Bronze Ingestion — v2 (Local ZIP support)

## Quick Start
1. Create a data root (for local test):
   - macOS/Linux: `/Users/<you>/Desktop/nnml_test`

2. Create a venv and install deps:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   # Optional for video metadata:
   # macOS: brew install ffmpeg
   # Ubuntu/Debian: sudo apt-get install -y ffmpeg
