import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import *
from tensorflow.keras.regularizers import l2
import numpy as np
import h5py

print("="*60)
print("WEIGHT TRANSFER FROM ORIGINAL TO FIXED MODEL")
print("="*60)

# Build the fixed model architecture
def build_fixed_model(input_shape=(130, 128), num_classes=6):
    inputs = Input(shape=input_shape)
    
    x = Reshape((input_shape[0], input_shape[1], 1))(inputs)
    
    x = Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.3)(x)
    
    x = Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.3)(x)
    
    x = Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)x
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.4)(x)
    
    shape = x.shape
    x = Reshape((shape[1], shape[2] * shape[3]))(x)
    
    x = Bidirectional(LSTM(128, return_sequences=True, dropout=0.4, recurrent_dropout=0.3))(x)
    lstm_out = Bidirectional(LSTM(64, return_sequences=True, dropout=0.4, recurrent_dropout=0.3))(x)
    
    attention_scores = Dense(1, activation='tanh')(lstm_out)
    attention_scores = Flatten()(attention_scores)
    attention_weights = Activation('softmax')(attention_scores)
    attention_weights = RepeatVector(128)(attention_weights)
    attention_weights = Permute([2, 1])(attention_weights)
    
    context_vector = Multiply()([lstm_out, attention_weights])
    context_vector = GlobalAveragePooling1D()(context_vector)
    context_vector = Dense(128)(context_vector)
    
    x = Dense(128, activation='relu', kernel_regularizer=l2(0.001))(context_vector)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    
    x = Dense(64, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = Dropout(0.5)(x)
    
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs)
    return model

print("\nBuilding fixed model architecture...")
fixed_model = build_fixed_model()

print("Loading weights from original model file...")
try:
    # Try to load weights directly from .keras file
    with h5py.File('final_cnn_bilstm_attention.keras', 'r') as f:
        if 'model_weights' in f:
            print("Found weights in .keras file")
            
            # Get layer names from fixed model
            layer_names = [layer.name for layer in fixed_model.layers if layer.get_weights()]
            
            print(f"\nTransferring weights for {len(layer_names)} layers...")
            
            weights_group = f['model_weights']
            transferred = 0
            
            for layer in fixed_model.layers:
                if not layer.get_weights():
                    continue
                
                layer_name = layer.name
                
                # Try to find matching weights in original model
                try:
                    # Check various possible group names
                    possible_paths = [
                        layer_name,
                        f"{layer_name}/{layer_name}",
                        f"model/{layer_name}"
                    ]
                    
                    for path in possible_paths:
                        if path in weights_group:
                            print(f"  ✓ {layer_name}")
                            # Load weights for this layer
                            layer_weights = []
                            layer_group = weights_group[path]
                            
                            for weight_name in layer_group:
                                weight_data = np.array(layer_group[weight_name])
                                layer_weights.append(weight_data)
                            
                            if len(layer_weights) > 0:
                                try:
                                    layer.set_weights(layer_weights)
                                    transferred += 1
                                except:
                                    print(f"    (shape mismatch, skipped)")
                            break
                except:
                    continue
            
            print(f"\n✓ Transferred weights for {transferred} layers")
            
            if transferred > 10:
                print("\nSaving model with transferred weights...")
                fixed_model.compile(
                    optimizer='adam',
                    loss='sparse_categorical_crossentropy',
                    metrics=['accuracy']
                )
                fixed_model.save('trained_fixed_model.keras')
                print("✓ Model saved as 'trained_fixed_model.keras'")
                print("\nUpdate app.py to use 'trained_fixed_model.keras'")
            else:
                print("\n⚠ Too few weights transferred. Will need to retrain.")
        else:
            print("Could not find weights in file structure")
            
except Exception as e:
    print(f"\nError: {e}")
    print("\nAlternative: We need to retrain the model with the fixed architecture.")

print("\n" + "="*60)
