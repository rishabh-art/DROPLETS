# DROPLETS v5

## Summary

v5 is a major architecture change from v3/v4's single mel-spectrogram CNN to separate amplitude and frequency representations combined by a classifier.

## Subversions

- [v5.o](v5.o/README.md): initial graph-generation and model scripts.
- [v5.o.1](v5.o.1/README.md): file-based CLI combining.
- [v5.o.2](v5.o.2/README.md): live capture combining.
- [v5.o.3](v5.o.3/README.md): menu/file workflow.

## Shared intent

```text
WAV
 -> amplitude/waveform plot
 -> frequency/STFT plot
 -> RGB image preprocessing
 -> amplitude model
 -> frequency model
 -> combined classifier
 -> class
```

The subversions differ in live/file capture, 150 vs. 128 image size, and label mappings.

## Significant changes

v5 removes the direct mel-spectrogram CNN as the only checked architecture and tests whether amplitude and frequency views improve or clarify classification. v6 later changes to raw amplitude/FFT vectors and serialized `.pkl` estimators rather than image CNNs.

No v5 subdirectory implements the DROPLETS volume formula or an integrated Pi/mobile product.
