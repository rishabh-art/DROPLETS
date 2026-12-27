# DROPLETS v6.o.3E

## Purpose

o.3E is the experimental ThingSpeak send-only branch. E is described in `README.txt` as experimental.

## `thingspeak.py`

The script constructs:

- `field1 = 0`
- `field2 = 0`
- configured write API key

It posts once to `https://api.thingspeak.com/update` and prints success/failure based on HTTP status.

## Scope

There is no RMS gate, recording, classifier, usage formula, or loop in o.3E. It isolates cloud payload/configuration and is intended as a connectivity experiment for the integrated o.3/o.3_ADAPTED monitor.
