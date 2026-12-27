# DROPLETS v7.oE

## Summary

v7.oE is a product-oriented snapshot. `App/` contains an Android APK and assets; `Product/` contains the Python monitoring/classification implementation and setup files.

The intended system is a mobile-facing app paired with the Python/device side.

## Layout

- `App/DROPLETS.apk`: packaged Android application.
- `App/Assets/`: fonts/assets.
- `Product/`: Python monitor, classifier, setup, requirements, and copied `venv`.

## Python intended flow

The product side follows adapted v6:

```text
microphone
 -> RMS gate
 -> 5-second WAV
 -> hierarchical .pkl classifier
 -> event mapping
 -> fixed usage estimate
 -> ThingSpeak update
```

See [Product/README.md](Product/README.md).

## Significance

v7.oE is the most explicit product/package snapshot before v8's MFCC redesign and v9's later monitor copy. E is repository naming and is not given a formal meaning by source.
