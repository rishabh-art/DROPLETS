import os
import librosa
import numpy as np

PROCESSED_DIR = "Processed"

def augment_audio(audio_file, output_dir):
    y, sr = librosa.load(audio_file, sr=44100)
    filename = os.path.basename(audio_file)
    base_name = filename.split(".")[0]

    augmentations = {
        "time_stretch": librosa.effects.time_stretch(y, rate=0.8),
        "pitch_shift_up": librosa.effects.pitch_shift(y, sr=sr, n_steps=2),
        "pitch_shift_down": librosa.effects.pitch_shift(y, sr=sr, n_steps=-2),
        "noise_injection": y + 0.005 * np.random.normal(0, 1, len(y)),
    }

    for name, augmented_y in augmentations.items():
        augmented_path = os.path.join(output_dir, f"{base_name}_{name}.npy")
        mfcc = librosa.feature.mfcc(y=augmented_y, sr=sr, n_mfcc=40)
        mfcc_scaled = np.mean(mfcc.T, axis=0)
        np.save(augmented_path, mfcc_scaled)
        print(f"Augmented and saved: {augmented_path}")

if __name__ == "__main__":
    for category in os.listdir(PROCESSED_DIR):
        category_path = os.path.join(PROCESSED_DIR, category)
        for file in os.listdir(category_path):
            augment_audio(os.path.join(category_path, file), category_path)
