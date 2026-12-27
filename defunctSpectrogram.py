# spectrogram.py
import os
import librosa
import numpy as np
from datetime import datetime

# Directories
base_dir = "Audio"
spectrogram_dir = "spectrogram"

# Ensure spectrogram directory exists
if not os.path.exists(spectrogram_dir):
    os.makedirs(spectrogram_dir)

# Function to create and save spectrogram with a unique name
def create_spectrogram(file_path, file_name):
    # Load the audio file
    y, sr = librosa.load(file_path, sr=22050)
    
    # Generate the mel spectrogram
    spect = librosa.feature.melspectrogram(y=y, sr=sr)
    log_spect = librosa.power_to_db(spect, ref=np.max)
    log_spect = np.resize(log_spect, (128, 128))  # Resize to 128x128 for consistency
    
    # Create unique name with file name and timestamp
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    spect_name = f"{file_name}_{timestamp}.npy"
    spect_path = os.path.join(spectrogram_dir, spect_name)
    
    # Save the spectrogram as a numpy array
    np.save(spect_path, log_spect)
    print(f"Spectrogram saved for {file_name} as {spect_name}")

# Process all audio files in the Audio directory
for class_dir in os.listdir(base_dir):
    class_path = os.path.join(base_dir, class_dir)
    if os.path.isdir(class_path):  # Check if it's a directory
        for file_name in os.listdir(class_path):
            file_path = os.path.join(class_path, file_name)
            if file_path.endswith('.wav'):  # Check for audio files (e.g., .wav)
                create_spectrogram(file_path, os.path.splitext(file_name)[0])
