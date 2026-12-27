# DROPLETS v6.o.1

## Summary

o.1 converts the separate amplitude/frequency idea into raw 22,050-value vectors consumed by serialized `.pkl` estimators.

## Intended flow

`extract_amplitude()` loads a WAV and uses `np.abs(y)`. `extract_frequency()` loads it and uses `np.abs(np.fft.fft(y))`. `pad_or_truncate()` zero-pads short vectors or takes the prefix of long vectors to 22,050. The amplitude model is reshaped `(1, -1)` and predicted; the amplitude label mapping is index 0→ClassA, 1→ClassB, 2→ClassC.

If amplitude predicts ClassB or ClassC, `Classify.py` loads the frequency model and maps index 0→ClassB or 1→ClassC. Flush/ClassA stops at the amplitude stage. The script prints amplitude/frequency data and final prediction.

`ampModel.py`, `freqModel.py`, `data.py`, and `record.py` support model/data preparation and capture.

## Technical details

- Target vector length: 22,050.
- Amplitude: absolute librosa waveform samples.
- Frequency: absolute NumPy FFT magnitude.
- Runtime format: joblib `.pkl`.
- Two-stage model hierarchy: amplitude A/B/C; frequency B/C.

## Changes

Compared with v5, o.1 eliminates graph image generation and CNN HDF5 inference from the classification path, using raw numeric features and serialized estimators. It is the basis for later v6/v7/v9 integration.
