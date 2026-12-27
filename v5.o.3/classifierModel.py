import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Concatenate, Flatten

# Function to build the frequency model
def build_frequency_model():
    inputs = Input(shape=(128, 128, 3), name='frequency_input')
    x = Flatten(name='frequency_flatten')(inputs)  # Flatten the input
    x = Dense(64, activation='relu', name='frequency_dense_1')(x)
    x = Dense(32, activation='relu', name='frequency_dense_2')(x)
    outputs = Dense(4, activation='softmax', name='frequency_output')(x)  # Output shape (None, 4)
    return Model(inputs, outputs, name='frequency_model')

# Function to build the amplitude model
def build_amplitude_model():
    inputs = Input(shape=(128, 128, 3), name='amplitude_input')
    x = Flatten(name='amplitude_flatten')(inputs)  # Flatten the input
    x = Dense(64, activation='relu', name='amplitude_dense_1')(x)
    x = Dense(32, activation='relu', name='amplitude_dense_2')(x)
    outputs = Dense(4, activation='softmax', name='amplitude_output')(x)  # Output shape (None, 4)
    return Model(inputs, outputs, name='amplitude_model')

# Function to train the classifier model
def train_classifier_model():
    # Build frequency and amplitude models
    frequency_model = build_frequency_model()
    amplitude_model = build_amplitude_model()

    # Create input layers for the classifier model
    frequency_input = Input(shape=(128, 128, 3), name='frequency_input_classifier')
    amplitude_input = Input(shape=(128, 128, 3), name='amplitude_input_classifier')

    # Get outputs from frequency and amplitude models
    frequency_output = frequency_model(frequency_input)
    amplitude_output = amplitude_model(amplitude_input)

    # Concatenate outputs directly
    concatenated_output = Concatenate(name='concatenated_output')([frequency_output, amplitude_output])

    # Add dense layer for final classification
    output = Dense(4, activation='softmax', name='classifier_output_layer')(concatenated_output)

    # Create the classifier model
    classifier_model = Model(inputs=[frequency_input, amplitude_input], outputs=output)

    classifier_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Dummy data for demonstration (replace with actual training data)
    import numpy as np
    frequency_data = np.random.rand(100, 128, 128, 3)  # 100 samples of frequency data
    amplitude_data = np.random.rand(100, 128, 128, 3)   # 100 samples of amplitude data
    labels = np.random.randint(0, 4, size=(100,))         # Random labels for 4 classes
    labels = tf.keras.utils.to_categorical(labels, num_classes=4)  # One-hot encode the labels

    classifier_model.fit([frequency_data, amplitude_data], labels, epochs=10)
    classifier_model.save('classifier_model.h5')

if __name__ == "__main__":
    train_classifier_model()