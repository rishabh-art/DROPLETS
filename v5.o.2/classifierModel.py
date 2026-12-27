import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_and_preprocess_data(directory, target_size=(150, 150)):
    datagen = ImageDataGenerator(rescale=1./255)
    generator = datagen.flow_from_directory(
        directory,
        target_size=target_size,
        batch_size=32,
        class_mode='categorical',
        shuffle=False,
        classes=['ClassA', 'ClassB', 'ClassD']
    )
    images = []
    labels = []
    for i in range(len(generator)):
        batch = next(generator)
        images.extend(batch[0])
        labels.extend(batch[1])
        if len(images) >= len(generator.filenames):
            break
    return np.array(images), np.array(labels)

def train_classifier_model(frequency_dir, amplitude_dir):
    # Load pre-trained models
    frequency_model = tf.keras.models.load_model('frequency_model.h5')
    amplitude_model = tf.keras.models.load_model('amplitude_model.h5')

    # Load and preprocess data
    freq_images, labels = load_and_preprocess_data(frequency_dir)
    amp_images, _ = load_and_preprocess_data(amplitude_dir)

    # Get predictions from pre-trained models
    freq_predictions = frequency_model.predict(freq_images)
    amp_predictions = amplitude_model.predict(amp_images)

    # Create and train the classifier model
    input_frequency = tf.keras.layers.Input(shape=(3,))
    input_amplitude = tf.keras.layers.Input(shape=(3,))

    x = tf.keras.layers.Concatenate()([input_frequency, input_amplitude])
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dense(3, activation='softmax')(x)

    classifier_model = tf.keras.models.Model(inputs=[input_frequency, input_amplitude], outputs=x)

    classifier_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    classifier_model.fit([freq_predictions, amp_predictions], labels, epochs=10, validation_split=0.2)
    
    classifier_model.save('classifier_model.h5')

if __name__ == "__main__":
    train_classifier_model('Frequency', 'Amplitude')
