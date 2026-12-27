# DROPLETS v5.o.3

## Purpose

v5.o.3 is a menu-oriented file classifier using 128 × 128 graph representations.

## Menu flow

`main()` offers:

1. Record audio
2. Classify audio
3. Exit

The classify branch assumes `Classify/user_recording.wav`. `record_audio()` is a stub: it does not call a capture library or write that file in the checked source.

## Classification

`classify_audio(audio_path)`:

1. loads with Librosa;
2. creates STFT/dB and waveform arrays;
3. saves `Frequency/temp.png` and `Amplitude/temp.png`;
4. loads both as 128 × 128 images;
5. converts and normalizes arrays;
6. obtains frequency/amplitude model predictions;
7. passes `[frequency_output, amplitude_output]` to `classifier_model.h5`;
8. maps argmax to `ClassA`–`ClassD`.

## Feedback

A wrong prediction asks for the correct class and moves `user_recording.wav` under `Audio/<correct_class>/`. A retraining section is only a placeholder comment.

## Technical details

- Graph image size: 128 × 128.
- Feature type: STFT/dB plus waveform.
- Models: three HDF5 files.
- Runtime input: `Classify/user_recording.wav`.

## Changes

v5.o.3 is a menu refinement of v5.o.1/v5.o.2, but the capture option is a stub, making it less complete as a runtime than v5.o.2.
