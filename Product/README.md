# DROPLETS v7.oE Product

## Overview

`Product/` contains the Python-side adapted v6 monitor and setup artifacts.

## Intended flow

```text
microphone
 -> 1-second RMS gate
 -> 5-second mono WAV
 -> amplitude model
 -> optional frequency model
 -> ClassA/B/C
 -> Flush/Tap/Shower
 -> fixed/duration estimate
 -> ThingSpeak
```

`driver.py` uses `SAMPLING_RATE=44100`, `DURATION=5`, and `THRESHOLD=0.02`. `is_audio_detected()` records one second and computes RMS. `record_audio()` writes `Classify/recorded.wav` as mono 16-bit PCM.

`Classify.py`:

1. loads `amplitude_model.pkl`;
2. extracts absolute waveform amplitude;
3. pads/truncates to 22,050;
4. predicts and maps A/B/C;
5. if B/C, loads `frequency_model.pkl`, extracts absolute FFT magnitude, and refines B/C.

## Usage rules

- Flush: 3 L/event.
- Tap: 0.1 L/s.
- Shower: 0.15 L/s.

The call uses default duration 5 seconds, giving 0.5 L for Tap and 0.75 L for Shower.

`update_thingspeak()` maps events to field1 1/2/3 and POSTs field2 cumulative usage.

## Files

- `driver.py`: monitoring/accounting/cloud.
- `Classify.py`: `.pkl` inference.
- `record.py`: capture support.
- `requirements.txt`: intended dependencies.
- setup instructions and copied `venv`.

## Changes from v6

v7.oE packages the adapted 3 L/0.1/0.15 monitor with product/setup assets and an app APK. The Python architecture is the v6 hierarchical `.pkl` line rather than v8's later MFCC model.
