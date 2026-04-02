#!/usr/bin/env python3
"""
CNN-BiLSTM + Attention for Speech Emotion Recognition
CREMA-D dataset implementation with data augmentation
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
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'

print("CNN-BiLSTM with Data Augmentation")
print("TensorFlow version:", tf.__version__)


class DataAugmentation:
    """
    Audio data augmentation techniques
    """
    
    @staticmethod
    def add_noise(audio, noise_factor=0.005):
        noise = np.random.randn(len(audio))
        augmented_audio = audio + noise_factor * noise
        return augmented_audio
    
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


class CNNBiLSTMEmotionRecognizer:
    """
    CNN-BiLSTM with data augmentation and regularization
    """
    
    def __init__(self, data_path, sample_rate=22050, duration=3.0, n_mels=128):
        self.data_path = data_path
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_mels = n_mels
        self.target_length = int(sample_rate * duration)
        self.augmenter = DataAugmentation()
        
        self.emotion_map = {
            'ANG': 0, 'DIS': 1, 'FEA': 2, 
            'HAP': 3, 'NEU': 4, 'SAD': 5
        }
        self.emotion_names = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad']
    
    def extract_mel_spectrogram(self, audio, sr):
        """
        Extract mel-spectrogram ensuring fixed length
        """
        if len(audio) < self.target_length:
            audio = np.pad(audio, (0, self.target_length - len(audio)))
        else:
            audio = audio[:self.target_length]
        
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_mels=self.n_mels, n_fft=2048, hop_length=512
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db.T
    
    def augment_audio(self, audio, sr):
        """
        Apply random augmentation to audio
        """
        augmentations = [
            lambda x: self.augmenter.add_noise(x),
            lambda x: self.augmenter.pitch_shift(x, sr, n_steps=np.random.randint(-2, 3)),
            lambda x: self.augmenter.time_shift(x)
        ]
        
        aug_func = np.random.choice(augmentations)
        return aug_func(audio)
    
    def load_dataset(self, use_augmentation=True, augmentation_factor=2):
        """
        Load CREMA-D dataset with optional data augmentation
        """
        wav_files = glob.glob(os.path.join(self.data_path, "*.wav"))
        
        if len(wav_files) == 0:
            raise FileNotFoundError(f"No WAV files found in {self.data_path}")
        
        print(f"Found {len(wav_files)} audio files")
        print(f"Data augmentation: {'Enabled' if use_augmentation else 'Disabled'}")
        if use_augmentation:
            print(f"Augmentation factor: {augmentation_factor}x")
        print("Extracting features...")
        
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
            if emotion_code not in self.emotion_map:
                continue
            
            try:
                y, sr = librosa.load(file_path, sr=self.sample_rate, duration=self.duration)
                
                mel_spec = self.extract_mel_spectrogram(y, sr)
                features.append(mel_spec)
                labels.append(self.emotion_map[emotion_code])
                
                if use_augmentation:
                    for _ in range(augmentation_factor):
                        aug_audio = self.augment_audio(y.copy(), sr)
                        aug_mel_spec = self.extract_mel_spectrogram(aug_audio, sr)
                        features.append(aug_mel_spec)
                        labels.append(self.emotion_map[emotion_code])
                        
            except Exception as e:
                print(f"Error processing {file_path}: {e}")
                continue
        
        X = np.array(features)
        y = np.array(labels)
        
        print(f"\nLoaded {len(X)} samples (including augmented)")
        print(f"Feature shape: {X.shape}")
        
        unique, counts = np.unique(y, return_counts=True)
        print("\nClass distribution:")
        for i, count in zip(unique, counts):
            print(f"  {self.emotion_names[i]}: {count} samples")
        
        return X, y
    
    def build_model(self, input_shape, num_classes=6):
        """
        Build CNN-BiLSTM + Attention model
        """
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
        x = Bidirectional(LSTM(64, return_sequences=True, dropout=0.4, recurrent_dropout=0.3))(x)
        
        attention = Dense(1, activation='tanh')(x)
        attention = Flatten()(attention)
        attention = Activation('softmax')(attention)
        attention = RepeatVector(128)(attention)
        attention = Permute([2, 1])(attention)
        
        x = Multiply()([x, attention])
        x = Lambda(lambda xin: tf.reduce_sum(xin, axis=1))(x)
        
        x = Dense(128, activation='relu', kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)
        
        x = Dense(64, activation='relu', kernel_regularizer=l2(0.001))(x)
        x = Dropout(0.5)(x)
        
        outputs = Dense(num_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs)
        return model
    
    def train(self, test_size=0.15, val_size=0.15, epochs=100, batch_size=32, use_augmentation=True):
        """
        Train CNN-BiLSTM model
        """
        print("\n" + "="*60)
        print("LOADING DATASET")
        print("="*60)
        X, y = self.load_dataset(use_augmentation=use_augmentation, augmentation_factor=2)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size, random_state=42, stratify=y_train
        )
        
        print(f"\nData splits:")
        print(f"  Train: {X_train.shape[0]} samples")
        print(f"  Validation: {X_val.shape[0]} samples")
        print(f"  Test: {X_test.shape[0]} samples")
        
        print("\n" + "="*60)
        print("BUILDING CNN-BiLSTM + ATTENTION MODEL")
        print("="*60)
        
        model = self.build_model(input_shape=X_train.shape[1:])
        
        model.compile(
            optimizer=Adam(learning_rate=0.0005),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("\nModel Architecture:")
        model.summary()
        print(f"\nTotal parameters: {model.count_params():,}")
        
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=30,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                patience=10,
                factor=0.5,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                'best_cnn_bilstm.keras',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        print("\n" + "="*60)
        print("TRAINING MODEL")
        print("="*60)
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"\nTest Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        
        y_pred = model.predict(X_test, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        print("\nDetailed Classification Report:")
        print(classification_report(y_test, y_pred_classes, target_names=self.emotion_names))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred_classes))
        
        print("\nPer-Class Accuracy:")
        for i, emotion in enumerate(self.emotion_names):
            class_mask = (y_test == i)
            if np.sum(class_mask) > 0:
                class_acc = np.sum(y_pred_classes[class_mask] == i) / np.sum(class_mask)
                print(f"  {emotion}: {class_acc:.4f} ({class_acc*100:.2f}%)")
        
        model.save('final_cnn_bilstm_attention.keras')
        print("\nModel saved as 'final_cnn_bilstm_attention.keras'")
        
        return {
            'model': model,
            'history': history,
            'test_accuracy': test_accuracy,
            'test_loss': test_loss
        }


if __name__ == "__main__":
    print("="*60)
    print("CNN-BiLSTM + ATTENTION WITH DATA AUGMENTATION")
    print("="*60)
    
    DATA_PATH = "C:/Users/HARTAJ SINGH/Downloads/Crema"
    
    if not os.path.exists(DATA_PATH):
        print(f"\n❌ Data path not found: {DATA_PATH}")
        exit()
    
    print(f"\n✓ Data path found: {DATA_PATH}")
    
    recognizer = CNNBiLSTMEmotionRecognizer(DATA_PATH)
    
    results = recognizer.train(
        test_size=0.15,
        val_size=0.15,
        epochs=100,
        batch_size=32,
        use_augmentation=True
    )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print("="*60)
    print(f"Final Test Accuracy: {results['test_accuracy']:.4f} ({results['test_accuracy']*100:.2f}%)")
    
    if results['test_accuracy'] >= 0.85:
        print("✓ Excellent performance achieved!")
    elif results['test_accuracy'] >= 0.75:
        print("✓ Good performance achieved!")
    else:
        print("Model training complete.")
