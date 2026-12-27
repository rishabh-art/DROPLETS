import os
import numpy as np
import librosa
import matplotlib.pyplot as plt

def extract_features(audio_path, class_name):
    y, sr = librosa.load(audio_path)
    
    # Frequency domain representation
    D = np.abs(librosa.stft(y))
    frequency_graph = librosa.amplitude_to_db(D, ref=np.max)
    
    # Amplitude representation
    amplitude_graph = y
    
    # Save frequency graph
    plt.figure(figsize=(10, 4))
    plt.imshow(frequency_graph, aspect='auto', origin='lower')
    plt.colorbar(format='%+2.0f dB')
    plt.title(f'Frequency Graph for {class_name}')
    plt.savefig(f'Frequency/{class_name}/{os.path.basename(audio_path)}.png')
    plt.close()
    
    # Save amplitude graph
    plt.figure(figsize=(10, 4))
    plt.plot(amplitude_graph)
    plt.title(f'Amplitude Graph for {class_name}')
    plt.savefig(f'Amplitude/{class_name}/{os.path.basename(audio_path)}.png')
    plt.close()

def process_audio_files():
    classes = ['ClassA', 'ClassB', 'ClassC', 'ClassD']
    for class_name in classes:
        class_path = os.path.join('Audio', class_name)
        for audio_file in os.listdir(class_path):
            if audio_file.endswith('.wav'):
                extract_features(os.path.join(class_path, audio_file), class_name)

if __name__ == "__main__":
    process_audio_files()