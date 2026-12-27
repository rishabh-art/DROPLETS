import os
import numpy as np
import librosa
import matplotlib.pyplot as plt

def process_audio_files(audio_dir, frequency_dir, amplitude_dir):
    classes = ['ClassA', 'ClassB', 'ClassC', 'ClassD']
    
    for class_name in classes:
        class_path = os.path.join(audio_dir, class_name)
        for filename in os.listdir(class_path):
            if filename.endswith('.wav'):
                file_path = os.path.join(class_path, filename)
                y, sr = librosa.load(file_path)
                
                # Compute amplitude envelope
                amplitude = np.abs(y)
                plt.figure()
                plt.plot(amplitude)
                plt.title(f'Amplitude of {filename}')
                plt.savefig(os.path.join(amplitude_dir, class_name, f'{filename}.png'))
                plt.close()
                
                # Compute frequency spectrum
                D = np.abs(librosa.stft(y))
                plt.figure()
                plt.imshow(librosa.amplitude_to_db(D, ref=np.max), aspect='auto', origin='lower')
                plt.title(f'Frequency of {filename}')
                plt.colorbar(format='%+2.0f dB')
                plt.savefig(os.path.join(frequency_dir, class_name, f'{filename}.png'))
                plt.close()

if __name__ == "__main__":
    process_audio_files('Audio', 'Frequency', 'Amplitude')