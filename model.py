# model.py
import os
import librosa
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from datetime import datetime

# Directories
base_dir = "Audio"
spectrogram_dir = "spectrogram"
classes = ["ClassA", "ClassB", "ClassC", "ClassD"]

# Ensure spectrogram directory exists
if not os.path.exists(spectrogram_dir):
    os.makedirs(spectrogram_dir)

# Function to create spectrogram
def create_spectrogram(y, sr):
    spect = librosa.feature.melspectrogram(y=y, sr=sr)
    log_spect = librosa.power_to_db(spect, ref=np.max)
    log_spect = np.resize(log_spect, (128, 128))
    return log_spect

# Data preparation
X, y = [], []  # Initialize as lists

def pad_or_truncate(y, target_length):
    """Pad or truncate the audio signal to the target length."""
    if len(y) < target_length:
        # Pad with zeros
        return np.pad(y, (0, target_length - len(y)), mode='constant')
    else:
        # Truncate
        return y[:target_length]

def augment_audio(y, sr):
    target_length = 22050  # Target length (1 second of audio at 22050 Hz)
    
    # Time stretching
    y_stretched = librosa.effects.time_stretch(y, rate=1.1)
    y_stretched = pad_or_truncate(y_stretched, target_length)

    # Pitch shifting
    y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=4)
    y_shifted = pad_or_truncate(y_shifted, target_length)

    # Original audio
    y = pad_or_truncate(y, target_length)

    return [y, y_stretched, y_shifted]

for label, class_name in enumerate(classes):
    class_dir = os.path.join(base_dir, class_name)
    for file_name in os.listdir(class_dir):
        file_path = os.path.join(class_dir, file_name)
        y_audio, sr = librosa.load(file_path, sr=22050)  # Load audio
        
        # Original and augmented spectrograms
        for aug_audio in augment_audio(y_audio, sr):
            spectrogram = create_spectrogram(aug_audio, sr)
            X.append(spectrogram)  # Append to list
            y.append(label)        # Append label to list

# Convert lists to NumPy arrays after appending all data
X = np.array(X).reshape(-1, 128, 128, 1)
y = np.array(y)  # Convert y to a NumPy array here
y = tf.keras.utils.to_categorical(y, num_classes=len(classes))

# Define CNN model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 1)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu'),
    layers.Dense(len(classes), activation='softmax')
])

# Compile and train the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X, y, epochs=20, batch_size=32, validation_split=0.2)
model.save("audio_classification_model.h5")
print("Model training complete and saved as 'audio_classification_model.h5'.")