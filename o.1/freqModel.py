import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

def load_frequency_data(frequency_dir):
    X, y = [], []
    classes = ['ClassB', 'ClassC']
    
    for idx, cls in enumerate(classes):
        cls_path = os.path.join(frequency_dir, cls)
        for filename in os.listdir(cls_path):
            if filename.endswith('.npy'):
                frequency_data = np.load(os.path.join(cls_path, filename))
                X.append(frequency_data)
                y.append(idx)
    
    target_length = 22050
    X = [pad_or_truncate(f, target_length) for f in X]
    
    return np.array(X), np.array(y)

def pad_or_truncate(data, target_length):
    if len(data) < target_length:
        return np.pad(data, (0, target_length - len(data)), 'constant')
    else:
        return data[:target_length]

def train_model(X, y):
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier()
    model.fit(X_train.reshape(len(X_train), -1), y_train)
    accuracy = model.score(X_val.reshape(len(X_val), -1), y_val)
    print(f"Frequency Model Validation Accuracy: {accuracy}")
    joblib.dump(model, 'frequency_model.pkl')

if __name__ == "__main__":
    X, y = load_frequency_data('Audio/Frequency')
    train_model(X, y)