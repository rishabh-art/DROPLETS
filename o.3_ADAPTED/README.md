# DROPLETS v6.o.3_ADAPTED

## Purpose

This is an adapted o.3 monitor.

## Intended flow

`driver.py`:

1. records a one-second RMS gate at 44.1 kHz;
2. compares RMS to 0.02;
3. records five seconds to `Classify/recorded.wav`;
4. calls `predict()` in `Classify.py`;
5. maps `ClassA/B/C` to Flush/Tap/Shower;
6. computes usage and POSTs to ThingSpeak.

The adapted rates are:

- Flush: 3 L/event.
- Tap: 0.1 L/s.
- Shower: 0.15 L/s.

With the default five-second call, Tap uses 0.5 L and Shower 0.75 L.

## Changes from o.3

o.3 uses 6 L Flush, 0.2 L/s Tap, and 0.5 L/s Shower. o.3_ADAPTED is lower-volume calibration constants and/or a later adaptation of the same architecture.

The copied `venv` is environment support; activation metadata can contain machine-specific paths.
