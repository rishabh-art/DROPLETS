import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense

def train_amplitude_model():
    # Image Data Generator
    datagen = ImageDataGenerator(rescale=1./255)
    train_generator = datagen.flow_from_directory(
        'Amplitude',
        target_size=(128, 128),
        batch_size=32,
        class_mode='categorical'
    )

    # Build the model using the Functional API
    inputs = Input(shape=(128, 128, 3), name='amplitude_input')
    x = Conv2D(32, (3, 3), activation='relu', name='amplitude_conv1')(inputs)
    x = MaxPooling2D(pool_size=(2, 2), name='amplitude_pool1')(x)
    x = Flatten(name='amplitude_flatten')(x)
    x = Dense(64, activation='relu', name='amplitude_dense1')(x)
    outputs = Dense(4, activation='softmax', name='amplitude_output')(x)

    model = tf.keras.models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(train_generator, epochs=10)
    model.save('amplitude_model.h5')

if __name__ == "__main__":
    train_amplitude_model()