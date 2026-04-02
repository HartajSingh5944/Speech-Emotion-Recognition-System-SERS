#!/usr/bin/env python3
"""
CNN Baseline Model for Speech Emotion Recognition
CREMA-D dataset implementation
"""

import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import os
import glob
import warnings

np.random.seed(42)
tf.random.set_seed(42)
warnings.filterwarnings('ignore')

class CREMAD_CNN_Baseline:
    """
    CNN Baseline Model for Speech Emotion Recognition on CREMA-D
    """
    
    def __init__(self, data_path, sample_rate=22050, duration=3.0):
        self.data_path = data_path
        self.sample_rate = sample_rate
        self.duration = duration
        self.target_length = int(sample_rate * duration)
        
        self.emotion_map = {
            'ANG': 0, 'DIS': 1, 'FEA': 2, 
            'HAP': 3, 'NEU': 4, 'SAD': 5
        }
        self.emotion_names = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad']
    
    def extract_features(self, file_path):
        """
        Extract audio features with statistics
        """
        try:
            y, sr = librosa.load(file_path, sr=self.sample_rate, duration=self.duration)
            
            if len(y) < self.target_length:
                y = np.pad(y, (0, self.target_length - len(y)))
            else:
                y = y[:self.target_length]
            
            # MFCC features
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=2048, hop_length=512)
            mfcc_features = np.concatenate([
                np.mean(mfcc, axis=1),
                np.std(mfcc, axis=1),
                np.max(mfcc, axis=1),
                np.min(mfcc, axis=1)
            ])
            
            # Mel-spectrogram features
            mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40, n_fft=2048, hop_length=512)
            mel_features = np.concatenate([
                np.mean(mel_spec, axis=1),
                np.std(mel_spec, axis=1)
            ])
            
            # Chroma features
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            chroma_features = np.concatenate([
                np.mean(chroma, axis=1),
                np.std(chroma, axis=1)
            ])
            
            # Spectral features
            spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
            spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
            zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(y))
            rms_energy = np.mean(librosa.feature.rms(y=y))
            
            all_features = np.concatenate([
                mfcc_features,
                mel_features,
                chroma_features,
                [spectral_centroid, spectral_rolloff, zero_crossing_rate, rms_energy]
            ])
            
            return all_features
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return None
    
    def load_dataset(self):
        """
        Load and process the CREMA-D dataset
        """
        wav_files = glob.glob(os.path.join(self.data_path, "*.wav"))
        
        if len(wav_files) == 0:
            raise FileNotFoundError(f"No WAV files found in {self.data_path}")
        
        print(f"Found {len(wav_files)} audio files")
        print("Extracting features...")
        
        features = []
        labels = []
        
        for i, file_path in enumerate(wav_files):
            if i % 500 == 0:
                print(f"Processing file {i}/{len(wav_files)}")
            
            filename = os.path.basename(file_path)
            parts = filename.split('_')
            
            if len(parts) < 3:
                continue
                
            emotion_code = parts[2]
            if emotion_code not in self.emotion_map:
                continue
            
            feature = self.extract_features(file_path)
            if feature is not None:
                features.append(feature)
                labels.append(self.emotion_map[emotion_code])
        
        X = np.array(features)
        y = np.array(labels)
        
        print(f"\nSuccessfully loaded {len(X)} samples")
        print(f"Feature shape: {X.shape}")
        
        unique, counts = np.unique(y, return_counts=True)
        print("\nClass distribution:")
        for i, count in zip(unique, counts):
            print(f"  {self.emotion_names[i]}: {count} samples")
        
        return X, y
    
    def create_model(self, input_dim, n_classes=6):
        """
        Create CNN baseline model
        """
        model = Sequential([
            Dense(512, activation='relu', input_shape=(input_dim,)),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(0.4),
            
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.4),
            
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            
            Dense(n_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, test_size=0.2, val_size=0.2, epochs=150, batch_size=32):
        """
        Train the CNN baseline model
        """
        print("\n" + "="*60)
        print("LOADING DATASET")
        print("="*60)
        X, y = self.load_dataset()
        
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
        
        model = self.create_model(input_dim=X.shape[1])
        
        print("\n" + "="*60)
        print("CNN BASELINE MODEL ARCHITECTURE")
        print("="*60)
        model.summary()
        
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
                factor=0.3,
                min_lr=1e-7,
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
        cm = confusion_matrix(y_test, y_pred_classes)
        print(cm)
        
        print("\nPer-Class Accuracy:")
        for i, emotion in enumerate(self.emotion_names):
            class_mask = (y_test == i)
            if np.sum(class_mask) > 0:
                class_acc = np.sum(y_pred_classes[class_mask] == i) / np.sum(class_mask)
                print(f"  {emotion}: {class_acc:.4f} ({class_acc*100:.2f}%)")
        
        model.save('cnn_baseline_cremad.h5')
        print("\nModel saved as 'cnn_baseline_cremad.h5'")
        
        return {
            'model': model,
            'history': history,
            'test_accuracy': test_accuracy,
            'test_loss': test_loss,
            'X_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred_classes
        }

if __name__ == "__main__":
    print("="*60)
    print("CNN BASELINE FOR SPEECH EMOTION RECOGNITION")
    print("="*60)
    
    DATA_PATH = "C:/Users/HARTAJ SINGH/Downloads/Crema"
    
    if not os.path.exists(DATA_PATH):
        print(f"\n Error: Data path {DATA_PATH} not found!")
        exit()  
    
    print(f"\n Data path found: {DATA_PATH}")
    
    baseline = CREMAD_CNN_Baseline(DATA_PATH)
    
    print("\nStarting training...")
    results = baseline.train(
        test_size=0.2,
        val_size=0.2,
        epochs=150,
        batch_size=32
    )
    
    print("\n" + "="*60)
    print("training done :)")
    print("="*60)
    print(f"Final Test Accuracy: {results['test_accuracy']:.4f} ({results['test_accuracy']*100:.2f}%)")
