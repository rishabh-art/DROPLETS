# DROPLETS v6.o.3

## Summary

o.3 is the first extensive v6 monitor/usage/ThingSpeak integration.

## Intended flow

`driver.py` listens continuously. `is_audio_detected()` records one second of mono float32 audio at 44.1 kHz, computes RMS, and compares it with 0.02. Above threshold, `record_audio()` captures five seconds and writes mono 16-bit PCM `Classify/recorded.wav`.

`predict()` in `Classify.py` loads 22,050-vector `.pkl` amplitude/frequency estimators and hierarchical labels. `driver.py` maps `ClassA`→Flush, `ClassB`→Tap, `ClassC`→Shower.

Rates are:

| Event | Rule |
|---|---|
| Flush | 6 liters/event |
| Tap | 5 seconds × 0.2 liters/second |
| Shower | 5 seconds × 0.5 liters/second |

The monitor adds the result to `total_water_usage`, prints the total, and POSTs field1 event code and field2 cumulative liters to ThingSpeak.

## Technical details

- RMS threshold: 0.02.
- Listening window: 1 second.
- Recorded clip: 5 seconds, mono, 44.1 kHz.
- Fixed-duration tap/shower call: default 5 seconds.
- Cloud: HTTP POST to ThingSpeak.

## Changes

o.3 is v6's major product integration step: live gate + record + classifier + accounting + cloud. It contains environment-specific credentials and fixed estimates that should be treated as implementation constants rather than measurements.
