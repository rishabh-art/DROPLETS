import librosa
import numpy as np
import tensorflow as tf

MODEL_PATH = "model/advanced_water_model.h5"

def preprocess_live_audio(audio_path):
    y, sr = librosa.load(audio_path, sr=44100)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)

def predict_audio(audio_path):
    model = tf.keras.models.load_model(MODEL_PATH)
    features = preprocess_live_audio(audio_path)
    features = np.expand_dims(features, axis=0)
    predictions = model.predict(features)
    class_labels = {0: "Flush", 1: "Tap", 2: "Shower", 3: "Background"}
    print(f"Predicted class: {class_labels[np.argmax(predictions)]}")

if __name__ == "__main__":
    predict_audio("live_audio.wav")
