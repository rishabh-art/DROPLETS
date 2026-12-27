import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import os

def load_base_models():
    # Define the input shape for both frequency and amplitude models
    input_shape = (128, 128, 3)
    
    # Load the pre-trained frequency and amplitude model architectures and weights without their names
    freq_model_temp = tf.keras.models.load_model('frequency_model.h5')
    amp_model_temp = tf.keras.models.load_model('amplitude_model.h5')
    
    # Re-create the models with new instances to avoid naming conflicts
    freq_model = models.Sequential(name="Frequency_Model")
    for layer in freq_model_temp.layers:
        freq_model.add(layer)

    amp_model = models.Sequential(name="Amplitude_Model")
    for layer in amp_model_temp.layers:
        amp_model.add(layer)

    # Define input layers with unique names for concatenation
    freq_input = layers.Input(shape=input_shape, name="freq_input")
    amp_input = layers.Input(shape=input_shape, name="amp_input")

    # Obtain the outputs from each model using the new inputs
    freq_output = freq_model(freq_input)
    amp_output = amp_model(amp_input)

    # Re-create each model with specified inputs and outputs
    freq_model = models.Model(inputs=freq_input, outputs=freq_output, name="Frequency_Model")
    amp_model = models.Model(inputs=amp_input, outputs=amp_output, name="Amplitude_Model")
    
    return freq_model, amp_model

def create_combined_model():
    # Load base models with renamed instances
    freq_model, amp_model = load_base_models()
    
    # Concatenate outputs from frequency and amplitude models
    combined_input = layers.concatenate([freq_model.output, amp_model.output])
    x = layers.Dense(128, activation='relu')(combined_input)
    x = layers.Dense(4, activation='softmax')(x)  # Output layer for 4 classes

    # Create the combined model with both inputs and final output
    combined_model = models.Model(inputs=[freq_model.input, amp_model.input], outputs=x, name="Combined_Classifier_Model")
    combined_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    return combined_model

def prepare_combined_data():
    # Verify existence of directories
    if not os.path.isdir('Frequency') or not os.path.isdir('Amplitude'):
        raise FileNotFoundError("Frequency or Amplitude directory not found.")
    
    # Create data generators for frequency and amplitude data
    datagen = ImageDataGenerator(rescale=1./255)
    
    # Frequency and Amplitude data generators
    freq_data_gen = datagen.flow_from_directory(
        'Frequency', target_size=(128, 128), batch_size=32, class_mode='categorical', shuffle=True, seed=42
    )
    
    amp_data_gen = datagen.flow_from_directory(
        'Amplitude', target_size=(128, 128), batch_size=32, class_mode='categorical', shuffle=True, seed=42
    )
    
    # Custom generator for combined data
    while True:
        freq_batch = next(freq_data_gen)  # Corrected to use `next()`
        amp_batch = next(amp_data_gen)    # Corrected to use `next()`
        
        # Ensure batch sizes are the same
        if freq_batch[0].shape[0] != amp_batch[0].shape[0]:
            continue  # Skip if batch sizes don't match
            
        # Combine frequency and amplitude inputs for the combined model
        yield [freq_batch[0], amp_batch[0]], freq_batch[1]  # Outputs from both models with labels

def train_combined_model():
    combined_model = create_combined_model()
    
    # Use combined data generator for training
    combined_data_generator = prepare_combined_data()
    
    # Number of steps per epoch (approximate as number of samples / batch size)
    steps_per_epoch = min(len(os.listdir('Frequency/ClassA')), len(os.listdir('Amplitude/ClassA'))) // 32
    
    # Train the model on the combined data generator
    combined_model.fit(combined_data_generator, steps_per_epoch=steps_per_epoch, epochs=10)
    
    # Save the combined model, ensuring the directory is accessible
    os.makedirs('model_saves', exist_ok=True)
    combined_model.save('model_saves/combined_model.h5')

if __name__ == "__main__":
    train_combined_model()
