from flask import Flask, jsonify, send_from_directory, request, send_file
import os
import io
import pickle
import numpy as np
from gtts import gTTS

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

pkl_path = os.path.join(BASE_DIR, "sign_model.pkl")
custom_data = pickle.load(open(pkl_path, "rb")) if os.path.exists(pkl_path) else None

@app.route('/')
def index():
    if os.path.exists(os.path.join(BASE_DIR, 'index.html')):
        return send_from_directory(BASE_DIR, 'index.html')
    return send_from_directory(os.path.join(BASE_DIR, 'templates'), 'index.html')

@app.route('/predict_sign', methods=['POST'])
def predict_sign():
    data = request.get_json()
    lm = data.get('landmarks', [])
    if not lm or len(lm) < 21:
        return jsonify({'sign': 'Scanning...'})

    # 1. Check Custom Trained Gestures (sign_model.pkl)
    if custom_data is not None:
        coords = np.array([val for pt in lm for val in (pt['x'], pt['y'], pt['z'])])
        dists = np.linalg.norm(custom_data["X"] - coords, axis=1)
        min_idx = np.argmin(dists)
        if dists[min_idx] < 0.85:
            return jsonify({'sign': str(custom_data["y"][min_idx])})

    # 2. Built-in Rule-Based Gestures
    thumb_up = lm[4]['y'] < lm[3]['y'] < lm[2]['y']
    index_up = lm[8]['y'] < lm[6]['y']
    middle_up = lm[12]['y'] < lm[10]['y']
    ring_up = lm[16]['y'] < lm[14]['y']
    pinky_up = lm[20]['y'] < lm[18]['y']

    if index_up and middle_up and ring_up and pinky_up:
        return jsonify({'sign': 'Hello'})
    if thumb_up and not index_up and not middle_up:
        return jsonify({'sign': 'Yes'})
    if index_up and pinky_up and not middle_up:
        return jsonify({'sign': 'I Love You'})
    if index_up and middle_up and not ring_up:
        return jsonify({'sign': 'Peace'})

    return jsonify({'sign': 'Scanning...'})

@app.route('/generate_audio', methods=['POST'])
def generate_audio():
    data = request.get_json()
    text = data.get('text', '').strip()
    lang = data.get('lang', 'en')
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    tts = gTTS(text=text, lang=lang)
    mp3_fp = io.BytesIO()
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    return send_file(mp3_fp, mimetype='audio/mpeg', as_attachment=False, download_name='signbridge_voice.mp3')

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)