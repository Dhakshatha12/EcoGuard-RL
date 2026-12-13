# Setup Guide (Windows and Linux)

This project is **simulation only** (Digital Twin with assumed motor parameters).
No hardware or ESP32 connection is required.

## 1. Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
```

If PowerShell blocks script activation, run:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Or run commands directly without activating:
```powershell
.\.venv\Scripts\pytest.exe -q
.\.venv\Scripts\python.exe main.py dashboard
```

## 2. Linux / macOS (bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
```

For exact environment reproduction, use the lockfile:
```bash
pip install -r requirements-lock.txt
```

## 3. Quick Smoke Check

```bash
python main.py evaluate --days 5
python main.py faults
python main.py dashboard
```
