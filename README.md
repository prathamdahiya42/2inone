# WASAPI Audio Mirror

Windows desktop app built with `customtkinter`, `pyaudiowpatch`, and `sounddevice` that captures system audio from a selected output device via WASAPI loopback and mirrors it in real time to one or two output devices (such as two pairs of Bluetooth earbuds).

## Features

- **Source, Mirror to, & Mirror to 2 dropdowns** — mirror system audio to one or two output devices simultaneously
- **Bluetooth A2DP compatibility** — uses `WasapiSettings(auto_convert=True)`, adaptive buffering (`blocksize=0`), automatic fallback from WASAPI to DirectSound/MME, and prefers Stereo (`A2DP`) endpoints over `Hands-Free` (`HFP`)
- **BT / Sound** shortcut & **Refresh** button to open Windows Bluetooth settings and re-scan hot-plugged devices
- **Start / Stop** mirroring toggle with live signal/silence detection
- **Mirror Volume** slider (`0–100%`) with click-free gain ramping
- **Delay** slider (`0–500 ms`) with jitter/clock-drift compensation
- **Graceful disconnect handling** and live status/error reporting

## Using Two Bluetooth Earbuds

1. Click **BT / Sound** (or open Windows Bluetooth Settings) and connect **both** pairs of earbuds.
2. Click **Refresh** in the app, and make sure you pick the **Stereo / Headphones** entries (avoid `[Hands-Free]` entries, which force mono call mode).
3. Choose either routing setup:
   - **Direct + Mirror**: Set **Source** to Earbud 1 (Windows Default output), **Mirror to** to Earbud 2, and **Mirror to 2** to `None (Single Mirror)`.
   - **Dual Mirror (2-in-1)**: Set **Source** to your Speakers / default output device, **Mirror to** to Earbud 1, and **Mirror to 2** to Earbud 2.

## Run from Source

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python audio_mirror.py
```

## Build a Standalone `.exe` with PyInstaller

1. Install PyInstaller in your active virtual environment:

   ```powershell
   pip install pyinstaller
   ```

2. Build a single-file, windowed executable (collecting `customtkinter` theme assets, `sounddevice` PortAudio DLLs, and `pyaudiowpatch` binaries):

   ```powershell
   pyinstaller --noconfirm --onefile --windowed --name "WASAPI Audio Mirror" --collect-all customtkinter --collect-all sounddevice --collect-all pyaudiowpatch audio_mirror.py
   ```

3. Find the built executable at:

   ```text
   dist\WASAPI Audio Mirror.exe
   ```
