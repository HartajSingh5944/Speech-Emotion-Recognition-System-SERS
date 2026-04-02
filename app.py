from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import load_model
import warnings

warnings.filterwarnings('ignore')

# run command: py -3.11 app.py
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs('uploads', exist_ok=True)

# Global model variable
model = None
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad']


def load_model_func():
    global model

    if model is not None:
        return model

    print("Loading model...")
    try:
        model = load_model('trained_fixed_model.keras')
        print("Model loaded successfully!")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        raise


def extract_mel_spectrogram(audio_path, sample_rate=22050, duration=3.0, n_mels=128):
    y, sr = librosa.load(audio_path, sr=sample_rate, duration=duration)

    target_length = int(sample_rate * duration)
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)))
    else:
        y = y[:target_length]

    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=2048, hop_length=512
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db.T


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    file_path = None

    try:
        if model is None:
            load_model_func()

        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400

        audio_file = request.files['audio']

        if audio_file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        file_path = os.path.join(app.config['UPLOAD_FOLDER'], audio_file.filename)
        audio_file.save(file_path)

        print(f"Processing: {audio_file.filename}")

        try:
            features = extract_mel_spectrogram(file_path)
        except Exception as e:
            return jsonify({'error': f'Failed to process audio format: {str(e)}'}), 400

        features = np.expand_dims(features, axis=0)
        predictions = model.predict(features, verbose=0)[0]

        predicted_class = np.argmax(predictions)
        predicted_emotion = emotion_labels[predicted_class]
        confidence = float(predictions[predicted_class] * 100)

        all_predictions = {
            emotion_labels[i]: float(predictions[i] * 100)
            for i in range(len(emotion_labels))
        }

        print(f"Predicted: {predicted_emotion} ({confidence:.2f}%)")

        return render_template(
            'result.html',
            emotion=predicted_emotion,
            confidence=f"{confidence:.2f}",
            all_predictions=all_predictions
        )

    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Failed to process audio: {str(e)}'}), 500

    finally:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({'error': 'Audio file is too large. Maximum size is 16 MB.'}), 413


load_model_func()


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("Flask Server Starting...")
    print("Access at: http://localhost:5000")
    print("=" * 60 + "\n")
    app.run(debug=True, use_reloader=False)
