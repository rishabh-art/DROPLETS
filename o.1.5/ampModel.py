import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

def load_amplitude_data(amplitude_dir):
    X, y = [], []
    classes = ['ClassA', 'ClassB', 'ClassC']
    
    for idx, cls in enumerate(classes):
        cls_path = os.path.join(amplitude_dir, cls)
        for filename in os.listdir(cls_path):
            if filename.endswith('.npy'):
                amplitude_data = np.load(os.path.join(cls_path, filename))
                X.append(amplitude_data)
                y.append(idx)
    
    target_length = 22050
    X = [pad_or_truncate(a, target_length) for a in X]
    
    return np.array(X), np.array(y)

def pad_or_truncate(data, target_length):
    if len(data) < target_length:
        return np.pad(data, (0, target_length - len(data)), 'constant')
    else:
        return data[:target_length]

def train_model(X, y):
    X_train, X_val, y_train, y_val = train_test_split(X, y,test_size=0.2, random_state=42)
    model = RandomForestClassifier()
    model.fit(X_train.reshape(len(X_train), -1), y_train)
    accuracy = model.score(X_val.reshape(len(X_val), -1), y_val)
    print(f"Amplitude Model Validation Accuracy: {accuracy}")
    joblib.dump(model, 'amplitude_model.pkl')

if __name__ == "__main__":
    X, y = load_amplitude_data('Audio/Amplitude')
    train_model(X, y)