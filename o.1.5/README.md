# DROPLETS v6.o.1.5

## Purpose

o.1.5 is an iteration/copy of o.1's raw amplitude/frequency hierarchical classifier.

## Intended files

- `ampModel.py` / `freqModel.py`: feature model experiments.
- `data.py`: data preparation.
- `record.py`: capture.
- `Classify.py`: inference.

## Intended flow

The classifier loads a WAV, extracts absolute waveform amplitude or absolute FFT magnitude, pads/truncates to 22,050 values, reshapes to `(1,22050)`, and predicts with a serialized estimator.

Amplitude is intended to separate ClassA from ClassB/ClassC. Frequency is used to distinguish B from C. No new volume or cloud stage is implemented in this directory.

## Relationship to o.1

The repository does not identify a separate, documented model or feature change that makes o.1.5 architecturally different from o.1. It is intended to be read as an implementation iteration/copy, and neighboring o.1/o.2 scripts should be used to resolve naming or packaging differences.
