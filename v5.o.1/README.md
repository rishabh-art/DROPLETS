# DROPLETS v5.o.1

## Purpose

v5.o.1 implements a file-based CLI around v5.o's amplitude/frequency/combined concept.

## Data preparation

`data.py.process_audio_files(audio_dir, frequency_dir, amplitude_dir)` loops class directories and:

- saves absolute waveform amplitude plots;
- saves STFT magnitude/dB plots with lower origin and colorbar.

Output filenames include the source filename and are organized by class.

## Classification

`process_audio_file(file_path)` creates `temp_amplitude.png` and `temp_frequency.png`. `classify_audio_file()` loads:

- `amplitude_model.h5`
- `frequency_model.h5`
- `classifier_model.h5`

It resizes both temporary plots to 150 × 150, converts them to arrays, and normalizes to [0,1]. Each feature model predicts, and `classifier_model.predict([frequency_pred, amplitude_pred])` combines the vectors.

Argmax maps to Flush, Tap, Shower, or Background.

## User flow

`main()` repeatedly asks for an audio path. For `q` it exits. It checks existence, prints the result, and asks whether the result is correct. A negative answer asks for the correct label and prints a feedback acknowledgement; actual dataset update/retraining is not implemented.

## Technical details

- Input images: 150 × 150 × 3.
- Feature images: waveform amplitude and STFT.
- Model APIs: separate HDF5 predictions plus combined HDF5 input.
- Label mapping: Flush/Tap/Shower/Background.

## Changes from v5.o

v5.o.1 provides the missing file-to-model runtime sequence in outline and adds CLI feedback. v5.o's live capture stub becomes an existing-file workflow.
