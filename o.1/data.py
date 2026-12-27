import os
import numpy as np
import librosa

def extract_amplitude(audio_dir, output_dir):
    classes = ['ClassA', 'ClassB', 'ClassC']
    
    for cls in classes:
        cls_path = os.path.join(audio_dir, cls)
        output_cls_path = os.path.join(output_dir, cls)
        
        if not os.path.exists(output_cls_path):
            os.makedirs(output_cls_path)
        
        for filename in os.listdir(cls_path):
            if filename.endswith('.wav'):
                file_path = os.path.join(cls_path, filename)
                y, sr = librosa.load(file_path, sr=None)
                amplitude = np.abs(y)
                np.save(os.path.join(output_cls_path, filename.replace('.wav', '.npy')), amplitude)

def extract_frequency(audio_dir, output_dir):
    classes = ['ClassB', 'ClassC']
    
    for cls in classes:
        cls_path = os.path.join(audio_dir, cls)
        output_cls_path = os.path.join(output_dir, cls)
        
        if not os.path.exists(output_cls_path):
            os.makedirs(output_cls_path)
        
        for filename in os.listdir(cls_path):
            if filename.endswith('.wav'):
                file_path = os.path.join(cls_path, filename)
                y, sr = librosa.load(file_path, sr=None)
                frequency = np.fft.fft(y)
                np.save(os.path.join(output_cls_path, filename.replace('.wav', '.npy')), np.abs(frequency))

if __name__ == "__main__":
    extract_amplitude('Audio', 'Audio/Amplitude')
    extract_frequency('Audio', 'Audio/Frequency')