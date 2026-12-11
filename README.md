# Wingman Voice Pilot

Local Streamlit prototype for live rate/pitch/volume detection, baseline-relative state classification, and calibration loop visualization.

## Quick start
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Current scope
- Mic or file input
- Feature extraction (rate, pitch, volume)
- Running baseline
- Simple state rules (rushed / nervous / flat / normal)
- Live gauges + timeline
- Agent call + calibration panel
- Full CSV logging

Design notes live in `design-notes.md`. Companion Google Doc holds longer narrative.
