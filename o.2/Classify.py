import os
import numpy as np
import librosa
import joblib

def extract_amplitude(file_path):
    y, sr = librosa.load(file_path, sr=None)
    amplitude = np.abs(y)
    return amplitude

def extract_frequency(file_path):
    y, sr = librosa.load(file_path, sr=None)
    frequency = np.fft.fft(y)
    return np.abs(frequency)

def pad_or_truncate(data, target_length):
    if len(data) < target_length:
        return np.pad(data, (0, target_length - len(data)), 'constant')
    else:
        return data[:target_length]

def classify_amplitude(model_path, audio_path):
    model = joblib.load(model_path)
    amplitude = extract_amplitude(audio_path)
    target_length = 22050
    amplitude = pad_or_truncate(amplitude, target_length)
    
    amplitude_reshaped = amplitude.reshape(1, -1)
    prediction_index = model.predict(amplitude_reshaped)
    return prediction_index[0], amplitude

def classify_frequency(model_path, audio_path):
    model = joblib.load(model_path)
    frequency = extract_frequency(audio_path)
    target_length = 22050
    frequency = pad_or_truncate(frequency, target_length)
    
    frequency_reshaped = frequency.reshape(1, -1)
    prediction_index = model.predict(frequency_reshaped)
    return prediction_index[0], frequency

def get_class_label(index, model_type):
    if model_type == 'amplitude':
        class_labels = ['ClassA', 'ClassB', 'ClassC']
    else:  # frequency model
        class_labels = ['ClassB', 'ClassC']
    return class_labels[index]

if __name__ == "__main__":
    amplitude_model_path = 'amplitude_model.pkl'
    frequency_model_path = 'frequency_model.pkl'
    audio_path = 'Classify/recorded.wav'
    
    # Classify the audio using amplitude model
    amplitude_prediction_index, amplitude_data = classify_amplitude(amplitude_model_path, audio_path)
    predicted_class = get_class_label(amplitude_prediction_index, 'amplitude')
    
    print(f"Amplitude Prediction: {predicted_class}, Amplitude Data: {amplitude_data}")

    # If the prediction is ClassB or ClassC, classify using frequency model
    if predicted_class in ['ClassB', 'ClassC']:
        frequency_prediction_index, frequency_data = classify_frequency(frequency_model_path, audio_path)
        final_class = get_class_label(frequency_prediction_index, 'frequency')
        print(f"Frequency Prediction: {final_class}, Frequency Data: {frequency_data}")
    else:
        final_class = predicted_class

    print(f"Final Prediction: {final_class}")