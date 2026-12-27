# DROPLETS v6.o.2

## Summary

o.2 wraps o.1-style record/classify scripts in a subprocess real-time loop.

## Intended flow

`realtime.py` repeatedly:

1. runs `record.py` with `subprocess.run(["python", "record.py"])`;
2. runs `Classify.py`, capturing stdout;
3. searches stdout for `Final Prediction:`;
4. appends timestamp/prediction to `prediction_log.txt`;
5. waits 2 seconds.

The classifier prints intermediate amplitude/frequency and final output text, which `realtime.py` parses by splitting on `":"`.

## Technical details

- Orchestration: Python subprocesses.
- Inter-process contract: stdout text containing `Final Prediction:`.
- Output log: `prediction_log.txt`.
- Timing: fixed 2-second sleep.

## Changes

o.2 adds continuous orchestration but no direct in-process API or volume calculation.
