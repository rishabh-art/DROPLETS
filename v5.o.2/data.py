import os
import librosa
import matplotlib.pyplot as plt
import numpy as np

# Define directories
audio_dir = 'Audio'
frequency_dir = 'Frequency'
amplitude_dir = 'Amplitude'

# Process audio files for classes A, B, D only
classes = ['ClassA', 'ClassB', 'ClassD']

def create_frequency_and_amplitude_graphs():
    for class_label in classes:
        class_audio_dir = os.path.join(audio_dir, class_label)
        class_frequency_dir = os.path.join(frequency_dir, class_label)
        class_amplitude_dir = os.path.join(amplitude_dir, class_label)
        
        # Ensure directories exist
        os.makedirs(class_frequency_dir, exist_ok=True)
        os.makedirs(class_amplitude_dir, exist_ok=True)
        
        for filename in os.listdir(class_audio_dir):
            if filename.endswith('.wav'):
                file_path = os.path.join(class_audio_dir, filename)
                y, sr = librosa.load(file_path)
                
                # Frequency Graph
                D = np.abs(librosa.stft(y))
                plt.figure(figsize=(10, 4))
                plt.imshow(librosa.amplitude_to_db(D, ref=np.max), aspect='auto', origin='lower')
                plt.title(f'Frequency of {filename}')
                plt.colorbar(format='%+2.0f dB')
                plt.savefig(os.path.join(class_frequency_dir, f'{os.path.splitext(filename)[0]}_freq.png'))
                plt.close()
                
                # Amplitude Graph
                amplitude = np.abs(y)
                plt.figure(figsize=(10, 4))
                plt.plot(amplitude)
                plt.title(f'Amplitude of {filename}')
                plt.savefig(os.path.join(class_amplitude_dir, f'{os.path.splitext(filename)[0]}_amp.png'))
                plt.close()

if __name__ == "__main__":
    create_frequency_and_amplitude_graphs()
