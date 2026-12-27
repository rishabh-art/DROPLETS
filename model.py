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

# Function to create spectrogram and save it with a unique name
def create_spectrogram(file_path):
    y, sr = librosa.load(file_path, sr=22050)
    spect = librosa.feature.melspectrogram(y=y, sr=sr)
    log_spect = librosa.power_to_db(spect, ref=np.max)
    log_spect = np.resize(log_spect, (128, 128))

    # Generate a unique name using the current timestamp
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    spect_path = os.path.join(spectrogram_dir, f"spectrogram_{timestamp}.npy")
    np.save(spect_path, log_spect)

    return log_spect

# Data preparation
X, y = [], []
for label, class_name in enumerate(classes):
    class_dir = os.path.join(base_dir, class_name)
    for file_name in os.listdir(class_dir):
        file_path = os.path.join(class_dir, file_name)
        spectrogram = create_spectrogram(file_path)
        X.append(spectrogram)
        y.append(label)

X = np.array(X).reshape(-1, 128, 128, 1)
y = tf.keras.utils.to_categorical(y, num_classes=4)

# Define CNN model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(4, activation='softmax')
])

# Compile and train the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X, y, epochs=10, validation_split=0.2)
model.save("audio_classification_model.h5")
print("Model training complete and saved as 'audio_classification_model.h5'.")
