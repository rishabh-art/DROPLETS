import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

PROCESSED_DIR = "Processed"
MODEL_SAVE_PATH = "model/advanced_water_model.h5"
BATCH_SIZE = 16
EPOCHS = 25

def load_data():
    x, y = [], []
    class_labels = {label: idx for idx, label in enumerate(os.listdir(PROCESSED_DIR))}
    for label, idx in class_labels.items():
        label_dir = os.path.join(PROCESSED_DIR, label)
        for file in os.listdir(label_dir):
            features = np.load(os.path.join(label_dir, file))
            x.append(features)
            y.append(idx)
    x = np.array(x)
    y = tf.keras.utils.to_categorical(y, num_classes=len(class_labels))
    return x, y, class_labels

def build_model(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, 3, activation='relu')(inputs)
    x = layers.MaxPooling1D(2)(x)
    x = layers.LSTM(64, return_sequences=True)(x)
    x = layers.Attention()([x, x])
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    x, y, class_labels = load_data()
    model = build_model(input_shape=x.shape[1:], num_classes=len(class_labels))
    model.fit(x, y, batch_size=BATCH_SIZE, epochs=EPOCHS, validation_split=0.2)
    model.save(MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")
