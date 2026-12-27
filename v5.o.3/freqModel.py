import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense

def train_frequency_model():
    # Image Data Generator
    datagen = ImageDataGenerator(rescale=1./255)
    train_generator = datagen.flow_from_directory(
        'Frequency',
        target_size=(128, 128),
        batch_size=32,
        class_mode='categorical'
    )

    # Build the model using the Functional API
    inputs = Input(shape=(128, 128, 3), name='frequency_input')
    x = Conv2D(32, (3, 3), activation='relu', name='frequency_conv1')(inputs)
    x = MaxPooling2D(pool_size=(2, 2), name='frequency_pool1')(x)
    x = Flatten(name='frequency_flatten')(x)
    x = Dense(64, activation='relu', name='frequency_dense1')(x)
    outputs = Dense(4, activation='softmax', name='frequency_output')(x)

    model = tf.keras.models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(train_generator, epochs=10)
    model.save('frequency_model.h5')

if __name__ == "__main__":
    train_frequency_model()