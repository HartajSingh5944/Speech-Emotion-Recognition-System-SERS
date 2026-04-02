#!/usr/bin/env python3
"""
CNN-BiLSTM + Attention Model Training
Fixed architecture for deployment
"""

import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import *
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import glob
import warnings

np.random.seed(42)
tf.random.set_seed(42)
warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("="*60)
print("CNN-BiLSTM + ATTENTION TRAINING")
print("="*60)

DATA_PATH = "C:/Users/HARTAJ SINGH/Downloads/Crema"
emotion_map = {'ANG': 0, 'DIS': 1, 'FEA': 2, 'HAP': 3, 'NEU': 4, 'SAD': 5}
emotion_names = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad']

class DataAugmentation:
    @staticmethod
    def add_noise(audio, noise_factor=0.005):
        noise = np.random.randn(len(audio))
        return audio + noise_factor * noise
    
    @staticmethod
    def pitch_shift(audio, sr, n_steps=2):
        return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)
    
    @staticmethod
    def time_shift(audio, shift_max=0.2):
        shift = np.random.randint(int(len(audio) * shift_max))
        direction = np.random.choice(['left', 'right'])
        if direction == 'right':
            return np.pad(audio, (shift, 0), mode='constant')[:-shift]
        else:
            return np.pad(audio, (0, shift), mode='constant')[shift:]

augmenter = DataAugmentation()

def extract_mel_spectrogram(audio, sr, sample_rate=22050, duration=3.0, n_mels=128):
    target_length = int(sample_rate * duration)
    if len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)))
    else:
        audio = audio[:target_length]
    
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=n_mels, n_fft=2048, hop_length=512
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db.T

def augment_audio(audio, sr):
    augmentations = [
        lambda x: augmenter.add_noise(x),
        lambda x: augmenter.pitch_shift(x, sr, n_steps=np.random.randint(-2, 3)),
        lambda x: augmenter.time_shift(x)
    ]
    aug_func = np.random.choice(augmentations)
    return aug_func(audio)

print("\nLoading dataset...")
wav_files = glob.glob(os.path.join(DATA_PATH, "*.wav"))
print(f"Found {len(wav_files)} audio files")

features = []
labels = []

for i, file_path in enumerate(wav_files):
    if i % 500 == 0:
        print(f"Processing {i}/{len(wav_files)}")
    
    filename = os.path.basename(file_path)
    parts = filename.split('_')
    
    if len(parts) < 3:
        continue
        
    emotion_code = parts[2]
    if emotion_code not in emotion_map:
        continue
    
    try:
        y, sr = librosa.load(file_path, sr=22050, duration=3.0)
        
        mel_spec = extract_mel_spectrogram(y, sr)
        features.append(mel_spec)
        labels.append(emotion_map[emotion_code])
        
        # Data augmentation - 2x
        for _ in range(2):
            aug_audio = augment_audio(y.copy(), sr)
            aug_mel_spec = extract_mel_spectrogram(aug_audio, sr)
            features.append(aug_mel_spec)
            labels.append(emotion_map[emotion_code])
            
    except Exception as e:
        continue

X = np.array(features)
y = np.array(labels)

print(f"\nLoaded {len(X)} samples")
print(f"Feature shape: {X.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
)

print(f"\nTrain: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")

print("\nBuilding model...")

def build_model(input_shape, num_classes=6):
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
    x = BatchNormalization()(x)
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
    
    return Model(inputs, outputs)

model = build_model(X_train.shape[1:])

model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel summary:")
model.summary()

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=30, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', patience=10, factor=0.5, min_lr=1e-7, verbose=1),
    ModelCheckpoint('trained_fixed_model.keras', monitor='val_accuracy', save_best_only=True, verbose=1)
]

print("\n" + "="*60)
print("TRAINING STARTED")
print("="*60)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

print("\n" + "="*60)
print("EVALUATION")
print("="*60)

test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

y_pred = model.predict(X_test, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_classes, target_names=emotion_names))

model.save('trained_fixed_model.keras')
print("\n✓ Model saved as 'trained_fixed_model.keras'")
print("\nUpdate app.py to use 'trained_fixed_model.keras'")
