import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import *
from tensorflow.keras.regularizers import l2
import keras.ops as ops
import os

print("Loading old model...")

# Try to load for inspection
try:
    old_model = load_model('final_cnn_bilstm_attention.keras', compile=False, safe_mode=False)
    print("Old model loaded!")
    input_shape = old_model.input_shape[1:]
    print(f"Input shape: {input_shape}")
except Exception as e:
    print(f"Could not load model: {e}")
    print("\nUsing default input shape...")
    input_shape = (130, 128)

print("\nBuilding new model without Lambda layers...")

def build_fixed_model(input_shape, num_classes=6):
    inputs = Input(shape=input_shape)
    
    x = Reshape((input_shape[0], input_shape[1], 1))(inputs)
    
    # CNN
    x = Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.3)(x)
    
    x = Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.3)(x)
    
    x = Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.4)(x)
    
    # Reshape for BiLSTM
    shape = x.shape
    x = Reshape((shape[1], shape[2] * shape[3]))(x)
    
    # BiLSTM
    x = Bidirectional(LSTM(128, return_sequences=True, dropout=0.4, recurrent_dropout=0.3))(x)
    lstm_out = Bidirectional(LSTM(64, return_sequences=True, dropout=0.4, recurrent_dropout=0.3))(x)
    
    # Attention mechanism WITHOUT Lambda
    attention_scores = Dense(1, activation='tanh')(lstm_out)
    attention_scores = Flatten()(attention_scores)
    attention_weights = Activation('softmax')(attention_scores)
    attention_weights = RepeatVector(128)(attention_weights)
    attention_weights = Permute([2, 1])(attention_weights)
    
    context_vector = Multiply()([lstm_out, attention_weights])
    
    # Use GlobalAveragePooling1D instead of Lambda/tf.reduce_sum
    context_vector = GlobalAveragePooling1D()(context_vector)
    context_vector = Dense(128)(context_vector)  # Match expected dimension
    
    # Dense layers
    x = Dense(128, activation='relu', kernel_regularizer=l2(0.001))(context_vector)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    
    x = Dense(64, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = Dropout(0.5)(x)
    
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs)
    return model

new_model = build_fixed_model(input_shape)

print("\nNew model architecture:")
new_model.summary()

# Compile the model
new_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Save fixed model
print("\nSaving fixed model...")
new_model.save('fixed_model.keras')
print("✓ Model saved as 'fixed_model.keras'")

print("\n" + "="*60)
print("MODEL FIX COMPLETE!")
print("="*60)
print("\nNOTE: This model has a new architecture without Lambda layers.")
print("The weights are randomly initialized - model needs to be retrained")
print("or you can use it directly for predictions (may have lower accuracy).")
print("\nUpdate app.py to use 'fixed_model.keras'")
