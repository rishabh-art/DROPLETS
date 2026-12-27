import os
import librosa
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# Directories for the data
baseDir = "Audio"
classes = ["ClassA", "ClassB", "ClassC"]

def create_spectrogram(file_path):
    y, sr = librosa.load(file_path, sr=22050)
    spect = librosa.feature.melspectrogram(y=y, sr=sr)
    log_spect = librosa.power_to_db(spect, ref=np.max)
    log_spect = np.resize(log_spect, (128, 128))
    return log_spect

# Prepare data
X, y = [], []
for label, class_name in enumerate(classes):
    class_dir = os.path.join(baseDir, class_name)
    for file_name in os.listdir(class_dir):
        file_path = os.path.join(class_dir, file_name)
        spectrogram = create_spectrogram(file_path)
        X.append(spectrogram)
        y.append(label)

X = np.array(X).reshape(-1, 128, 128, 1)
y = tf.keras.utils.to_categorical(y, num_classes=3)

# Define the CNN model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(3, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X, y, epochs=10, validation_split=0.2)
