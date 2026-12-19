# Wingman Voice Lab

Multi-person local Streamlit prototype: **pick a profile** → auto **enrollment** if no baseline → **ECG-style live monitor**. Shared machine, separate baselines.

## Quick start

```bash
cd /Users/scottstanley/Code/wingman-voice-pilot
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/streamlit run app.py
```

## Tester flow (profile-first)

**Get started**, **Enroll**, and **Test** sit at the top of the sign-in screen and at the top of the page after sign-in. Get started explains the steps and holds the first baseline recording. Enroll and Test ask you to sign in first.

1. **Who’s testing?** — Pick an existing profile or create one with a first and last name.  
2. **No baseline?** — Straight into enrollment. Each phrase shows **Speak: …** in large type (Neutral / Frustrated / Rushed) *before* you record.  
3. **Baseline exists?** — Live monitor for that profile.  
4. **Record** — Big labeled **Start recording** → speak → big labeled **Stop recording** (or **Cancel**). No tiny mic/delete icons.  
5. After **frustrated** or **rushed** takes only: **Did we hear that right?** (Yes / No / Skip). Neutral baseline lines never ask that.  
6. After baseline: open **Enroll** or **Test** from the page navigation.  
7. **Enroll** — tap one of the family pills (neutral, happy, rushed, frustrated, nervous, thinking, suppressed, sad or withdrawn) → Speak: cue → Start/Stop; take is **enrolled as that family** (model guess is secondary). A test take can show more than one family when each is clearly present.  
8. **Test** — record a soundbite; see **model prediction** as primary, deltas, chart, words. A mix is shown with the family names, such as Happy and Rushed. **Correct this take** can keep more than one family.  
9. While recording — metrics/badge/chart refresh from live mic snapshots (~1 Hz). Mean volume is judged against the current microphone’s baseline. A new mic asks for a normal take before volume counts fully.  
10. **Switch profile** from the sidebar when the next person sits down.  
11. **Re-enroll** from **Settings → Re-enroll baseline** (clears this profile’s baseline and restarts the wizard).

### Enrollment phrases (edit in `enrollment.py`)

1. Everyday pace — **Neutral · everyday pace** (baseline)  
2. Neutral narration — **Neutral · everyday pace** (baseline)  
3. Steady read — **Neutral · everyday pace** (baseline)  
4. Frustrated take — **Frustrated** (styled; feedback after)  
5. Rushed take — **Rushed / impatient** (styled; feedback after)  

Need ≥2 recorded neutrals to lock a baseline.

## Hosted testing

The Streamlit process is the server. Profile files are the persistence backend.

```bash
export WINGMAN_HOSTED=1
export WINGMAN_DATA_DIR="$PWD/logs"
.venv/bin/streamlit run app.py --server.address=0.0.0.0
```

`WINGMAN_DATA_DIR` should point at a disk that survives restarts. From Admin, add a person by email address. Wingman emails that person a sign-in link when `RESEND_API_KEY` is set. Opening the link signs them in, and the same link opens their profile again later. A person who was already added can also ask the login screen to email a fresh link. A friend can also create an account with a first name, last name, email address, and password. They sign in later with that email address and password. The hosted page needs HTTPS before friends use the microphone. `WINGMAN_MAIL_FROM` sets the sender and defaults to `Wingman <hello@bigboy.build>`. `WINGMAN_PUBLIC_URL` or `RAILWAY_PUBLIC_DOMAIN` supplies the address used in emailed links.

The included `Dockerfile` runs the hosted app. Set `WINGMAN_HOSTED=1` and point `WINGMAN_DATA_DIR` at a persistent disk mounted at `/data`. The process listens on `$PORT`. Railway health checks can use `/_stcore/health`.

Local runs without `WINGMAN_HOSTED` still show the profile picker on this computer.

## Where data lives

```
logs/profiles/
  index.json                 # name ↔ id
  <profile_id>/
    profile.json
    baseline.json
    history.json             # takes + feedback
    calibration.json
    thresholds.json
    intensity.json
    recent_feedback.json
  ../access/accounts.json    # first name, last name, email, and password hashes
  ../access/login_links.json # personal login-link hashes, not the tokens
  ../access/invites.json     # invite hashes, not the codes
```

Switching profile switches this folder context. No raw audio stored.

## Admin (local)

- `?admin=1` or sidebar password `wingman` (`WINGMAN_ADMIN_PASSWORD` to override). This is a convenience gate for the owner, not a secret store.  
- View → **admin**: all profiles, hit rates, **Detection parameters** (per-family gates and thresholds), take browser, per-take JSON. Admin can delete a profile, which also removes its account and sign-in links.  

## Architecture

| Module | Role |
|--------|------|
| `app.py` | Thin shell + routing |
| `profile_gate.py` | First-screen pick/create profile |
| `profiles.py` | Profile index + folders |
| `enrollment.py` | Scripted baseline wizard |
| `record_controls.py` | CCv2 MediaRecorder — large Start / Stop text buttons |
| `monitor_charts.py` | ECG ECharts monitor |
| `feedback_ui.py` | Was that right? |
| `admin_view.py` | Gated multi-profile insights |
| `persistence.py` | Profile-scoped JSON logs |
| `voice_features.py` / `state_classifier.py` / `whisper_transcribe.py` | Signal path |
| `mic_volume.py` | Per-microphone volume baselines |

## Limitations

- Clip-based mic (custom Start/Stop recorder, not continuous streaming).  
- Whisper optional; first load downloads weights.  
- Local password / query gate only — not production auth.  

## Design notes

See `design-notes.md`.
