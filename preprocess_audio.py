import os
import librosa
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = "Data"
PROCESSED_DIR = "Processed"
BACKGROUND_FILE = "Data/Background/background_noise.wav"

def create_noise_profile():
    y, sr = librosa.load(BACKGROUND_FILE, sr=None)
    return np.mean(librosa.feature.melspectrogram(y=y, sr=sr), axis=1)

def preprocess_audio(input_file, output_dir, noise_profile=None):
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.basename(input_file)

    # Load audio
    y, sr = librosa.load(input_file, sr=44100)

    # Noise reduction
    if noise_profile is not None:
        S_full = librosa.feature.melspectrogram(y=y, sr=sr)
        S_clean = np.maximum(S_full - noise_profile[:, np.newaxis], 0)
        y = librosa.feature.inverse.mel_to_audio(S_clean)

    # Extract MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_scaled = np.mean(mfcc.T, axis=0)

    # Save features
    feature_path = os.path.join(output_dir, filename.replace(".wav", ".npy"))
    np.save(feature_path, mfcc_scaled)
    print(f"Saved features to {feature_path}")

if __name__ == "__main__":
    noise_profile = create_noise_profile()
    for category in os.listdir(DATA_DIR):
        category_path = os.path.join(DATA_DIR, category)
        output_path = os.path.join(PROCESSED_DIR, category)
        for file in os.listdir(category_path):
            preprocess_audio(os.path.join(category_path, file), output_path, noise_profile)
