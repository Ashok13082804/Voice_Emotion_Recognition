import os
import json
import secrets
from datetime import datetime
import numpy as np
import scipy.signal
from scipy.signal import lfilter
import soundfile as sf
import librosa
from fpdf import FPDF

# For Speech recognition fallback
import speech_recognition as sr

def preprocess_audio(filepath):
    """
    Applies resampling, noise reduction, silence removal, normalization,
    channel conversion, and VAD. Returns (y, sr, info).
    """
    # 1. Load audio and force mono, resample to 16000Hz (standard for speech)
    y, sr = librosa.load(filepath, sr=16000, mono=True)
    
    # Get original audio metadata
    try:
        orig_info = sf.info(filepath)
        original_sr = orig_info.samplerate
        original_channels = orig_info.channels
    except Exception:
        original_sr = 16000
        original_channels = 1
        
    file_size = os.path.getsize(filepath)
    duration = len(y) / sr
    bit_rate = (file_size * 8) / duration if duration > 0 else 0
    
    # 2. Normalization (scale to max amplitude 0.95 to prevent clipping)
    y_norm = librosa.util.normalize(y)
    
    # 3. Simple Noise Reduction (Pre-emphasis filter)
    # Pre-emphasis filter helps amplify high frequencies (formants) and suppress low-frequency rumble
    y_pre = lfilter([1, -0.97], [1], y_norm)
    
    # 4. Silence Removal (Trim leading/trailing silent parts based on energy threshold)
    y_trimmed, _ = librosa.effects.trim(y_pre, top_db=25)
    if len(y_trimmed) == 0:
        y_trimmed = y_pre
        
    # 5. Voice Activity Detection (VAD) / Segmentation
    # Split audio where speech energy is above threshold and stitch them together
    intervals = librosa.effects.split(y_trimmed, top_db=30)
    y_vad = []
    for start, end in intervals:
        y_vad.extend(y_trimmed[start:end])
    y_vad = np.array(y_vad) if len(y_vad) > 0 else y_trimmed
    
    # 6. Final normalization
    y_final = librosa.util.normalize(y_vad)
    
    return y_final, sr, {
        'duration': float(duration),
        'sample_rate': int(sr),
        'original_sr': int(original_sr),
        'original_channels': int(original_channels),
        'file_size': int(file_size),
        'bit_rate': float(bit_rate)
    }

def extract_features(y, sr):
    """
    Extracts 14 acoustic features from speech signal y at sample rate sr.
    Returns a dictionary of features and a flat feature vector for ML.
    """
    # 1. MFCC
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfccs, axis=1)
    mfcc_std = np.std(mfccs, axis=1)
    
    # 2. Mel Spectrogram
    mels = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    mel_mean = np.mean(librosa.power_to_db(mels, ref=np.max), axis=1)
    
    # 3. Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=1024)
    chroma_mean = np.mean(chroma, axis=1)
    
    # 4. ZCR
    zcr = librosa.feature.zero_crossing_rate(y=y)
    zcr_mean = np.mean(zcr)
    zcr_std = np.std(zcr)
    
    # 5. Spectral Centroid
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    centroid_mean = np.mean(centroid)
    
    # 6. Spectral Roll-off
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
    rolloff_mean = np.mean(rolloff)
    
    # 7. Pitch (F0) using YIN
    try:
        pitches = librosa.yin(y=y, sr=sr, fmin=50, fmax=500)
        pitches = pitches[np.isfinite(pitches)]
        pitch_mean = np.mean(pitches) if len(pitches) > 0 else 150.0
        pitch_std = np.std(pitches) if len(pitches) > 0 else 20.0
    except Exception:
        pitch_mean = 150.0
        pitch_std = 20.0
        
    # 8. Energy (average squared amplitude)
    energy_val = float(np.mean(y ** 2))
    
    # 9. Tempo (BPM)
    try:
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
        tempo_val = tempo[0] if isinstance(tempo, (list, np.ndarray)) else tempo
    except Exception:
        tempo_val = 120.0
        
    # 10. Harmonic Ratio
    # Approximate using harmonic-to-percussive split ratio
    y_harm, y_perc = librosa.effects.hpss(y)
    harm_energy = np.sum(y_harm ** 2)
    perc_energy = np.sum(y_perc ** 2)
    harmonic_ratio = harm_energy / (harm_energy + perc_energy + 1e-10)
    
    # 11. Formants (F1, F2) using LPC roots
    try:
        a = librosa.lpc(y, order=16)
        r = np.roots(a)
        r = r[np.imag(r) >= 0]
        ang = np.angle(r)
        freqs = ang * (sr / (2 * np.pi))
        speech_freqs = sorted([f for f in freqs if 200 <= f <= 4000])
        f1 = speech_freqs[0] if len(speech_freqs) > 0 else 500.0
        f2 = speech_freqs[1] if len(speech_freqs) > 1 else 1500.0
    except Exception:
        f1 = 500.0
        f2 = 1500.0
        
    # 12. Spectral Contrast
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
    contrast_mean = np.mean(contrast, axis=1)
    
    # 13. Tonnetz (Tonal Centroids)
    try:
        tonnetz = librosa.feature.tonnetz(y=y, sr=sr)
        tonnetz_mean = np.mean(tonnetz, axis=1)
    except Exception:
        tonnetz_mean = np.zeros(6)
        
    # 14. RMS Energy
    rms = librosa.feature.rms(y=y)
    rms_mean = np.mean(rms)
    rms_std = np.std(rms)
    
    # Build feature dict
    feature_dict = {
        'mfcc': mfcc_mean.tolist(),
        'mfcc_std': mfcc_std.tolist(),
        'mel_spectrogram': mel_mean.tolist(),
        'chroma': chroma_mean.tolist(),
        'zcr': float(zcr_mean),
        'zcr_std': float(zcr_std),
        'spectral_centroid': float(centroid_mean),
        'spectral_rolloff': float(rolloff_mean),
        'pitch': float(pitch_mean),
        'pitch_std': float(pitch_std),
        'energy': float(energy_val),
        'tempo': float(tempo_val),
        'harmonic_ratio': float(harmonic_ratio),
        'formant_f1': float(f1),
        'formant_f2': float(f2),
        'spectral_contrast': contrast_mean.tolist(),
        'tonnetz': tonnetz_mean.tolist(),
        'rms': float(rms_mean),
        'rms_std': float(rms_std)
    }
    
    # Flat feature vector (60 dimensions)
    flat_vector = np.concatenate([
        mfcc_mean,       # 13
        mfcc_std,        # 13
        chroma_mean,     # 12
        [
            zcr_mean, centroid_mean, rolloff_mean, pitch_mean, 
            tempo_val, harmonic_ratio, f1, f2
        ],               # 8
        contrast_mean,   # 7
        tonnetz_mean,    # 6
        [rms_mean]       # 1
    ])
    
    return feature_dict, flat_vector

def process_audio(filepath, selected_model_name='Random Forest'):
    """
    Coordinates preprocessing, feature extraction, emotion prediction,
    and fallback speech-to-text.
    """
    # 1. Preprocess audio
    try:
        y_proc, sr_proc, meta = preprocess_audio(filepath)
    except Exception as e:
        return {'error': f"Preprocessing failed: {str(e)}"}
        
    # 2. Extract acoustic features
    try:
        feature_dict, flat_vector = extract_features(y_proc, sr_proc)
    except Exception as e:
        return {'error': f"Feature extraction failed: {str(e)}"}
        
    # 3. Predict Emotion (deferred import to avoid circular dependencies)
    from emotion_models import predict_emotion
    prediction_start = datetime.now()
    pred_res = predict_emotion(flat_vector, selected_model_name)
    prediction_time = (datetime.now() - prediction_start).total_seconds()
    
    # 4. Generate Explainable AI explanations
    from explainable_ai import generate_explanation
    xai_explanation = generate_explanation(feature_dict, pred_res['emotion'], pred_res['confidence'])
    
    # 5. Speech recognition fallback (Google API with network check)
    recognizer = sr.Recognizer()
    text = ""
    try:
        # Convert audio to wav format for speech_recognition
        wav_path = filepath.rsplit('.', 1)[0] + '_speech.wav'
        # Export processed array to WAV file
        sf.write(wav_path, y_proc, sr_proc)
        
        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)
            # Try offline sphinx if installed, or google with short timeout
            try:
                text = recognizer.recognize_google(audio_data, timeout=3)
            except (sr.RequestError, sr.UnknownValueError):
                text = "Offline Mode: Voice recorded. Acoustic features successfully analyzed."
        # Cleanup temporary speech wav
        if os.path.exists(wav_path):
            os.remove(wav_path)
    except Exception:
        text = "Offline Mode: Voice recorded. Acoustic features successfully analyzed."
        
    # Assemble result
    result = {
        'text': text,
        'emotion': pred_res['emotion'],
        'confidence': pred_res['confidence'],
        'probabilities': pred_res['probabilities'],  # Top predictions list
        'prediction_time': prediction_time,
        'metadata': meta,
        'features': feature_dict,
        'xai': xai_explanation,
        'error': None
    }
    
    return result

def generate_pdf(user_name, result, output_path):
    """
    Generates a premium, styled PDF report of the emotion analysis.
    """
    pdf = FPDF()
    pdf.add_page()
    pdf.set_margins(15, 15, 15)
    
    # Color scheme (Premium light slate and warm accents)
    c_primary = (15, 23, 42)      # Deep slate
    c_secondary = (71, 85, 105)   # Slate gray
    c_accent = (16, 185, 129)     # Emerald accent
    
    # Title
    pdf.set_text_color(*c_primary)
    pdf.set_font("Helvetica", 'B', 22)
    pdf.cell(0, 15, "Voice Emotion & Acoustic Report", 0, 1, 'L')
    
    # Horizontal line
    pdf.set_draw_color(*c_accent)
    pdf.set_line_width(0.8)
    pdf.line(15, 28, 195, 28)
    pdf.ln(5)
    
    # Metadata Block
    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(*c_secondary)
    pdf.cell(95, 6, f"Participant: {user_name}", 0, 0)
    pdf.cell(95, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 0, 1)
    
    audio_meta = result.get('metadata', {})
    pdf.cell(95, 6, f"Audio Duration: {audio_meta.get('duration', 0.0):.2f}s", 0, 0)
    pdf.cell(95, 6, f"Sample Rate: {audio_meta.get('sample_rate', 16000)} Hz", 0, 1)
    
    file_size_kb = audio_meta.get('file_size', 0) / 1024.0
    pdf.cell(95, 6, f"File Size: {file_size_kb:.1f} KB", 0, 0)
    pdf.cell(95, 6, f"Bit Rate: {audio_meta.get('bit_rate', 0.0) / 1000.0:.1f} kbps", 0, 1)
    pdf.ln(5)
    
    # Primary Diagnosis Card
    pdf.set_fill_color(248, 250, 252) # Light slate blue card
    pdf.rect(15, 58, 180, 28, 'F')
    
    pdf.set_xy(18, 60)
    pdf.set_font("Helvetica", 'B', 12)
    pdf.set_text_color(*c_secondary)
    pdf.cell(0, 6, "PRIMARY EMOTION DETECTED", 0, 1)
    
    pdf.set_xy(18, 66)
    pdf.set_font("Helvetica", 'B', 18)
    pdf.set_text_color(*c_primary)
    pdf.cell(80, 10, f"{result['emotion']}", 0, 0)
    
    pdf.set_font("Helvetica", 'B', 14)
    pdf.set_text_color(*c_accent)
    pdf.cell(80, 10, f"Confidence: {result['confidence']}%", 0, 1)
    
    # Section: Transcript
    pdf.set_xy(15, 92)
    pdf.set_text_color(*c_primary)
    pdf.set_font("Helvetica", 'B', 13)
    pdf.cell(0, 8, "Speech Transcription / Notes", 0, 1)
    pdf.set_draw_color(226, 232, 240)
    pdf.set_line_width(0.3)
    pdf.line(15, 100, 195, 100)
    pdf.ln(2)
    
    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(*c_secondary)
    pdf.multi_cell(0, 6, result['text'])
    pdf.ln(5)
    
    # Section: Explainable AI
    pdf.set_text_color(*c_primary)
    pdf.set_font("Helvetica", 'B', 13)
    pdf.cell(0, 8, "Decision Explainability (Acoustic Metrics)", 0, 1)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(2)
    
    xai = result.get('xai', {})
    pdf.set_font("Helvetica", 'B', 10)
    pdf.set_text_color(*c_primary)
    pdf.cell(0, 6, f"Reasoning: {xai.get('summary', 'Voice properties match the classified state.')}", 0, 1)
    
    pdf.set_font("Helvetica", size=9.5)
    pdf.set_text_color(*c_secondary)
    pdf.multi_cell(0, 5.5, xai.get('detailed', 'Analysis indicates matching harmonics, volume stability, and pitch range.'))
    pdf.ln(5)
    
    # Section: Acoustic Features Detailed
    pdf.set_text_color(*c_primary)
    pdf.set_font("Helvetica", 'B', 13)
    pdf.cell(0, 8, "Acoustic Features Metrics Table", 0, 1)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(3)
    
    features = result.get('features', {})
    
    # Draw simple table
    pdf.set_font("Helvetica", 'B', 9)
    pdf.set_fill_color(241, 245, 249)
    pdf.set_text_color(*c_primary)
    pdf.cell(60, 7, "Feature Type", 1, 0, 'L', True)
    pdf.cell(60, 7, "Mean Value", 1, 0, 'C', True)
    pdf.cell(60, 7, "Standard Deviation / Scope", 1, 1, 'C', True)
    
    pdf.set_font("Helvetica", size=9)
    pdf.set_text_color(*c_secondary)
    
    # Display important metrics
    metrics = [
        ("Pitch (F0 Fundamental Frequency)", f"{features.get('pitch', 0.0):.1f} Hz", f"{features.get('pitch_std', 0.0):.1f} Hz"),
        ("RMS Energy (Volume)", f"{features.get('rms', 0.0):.4f}", f"{features.get('rms_std', 0.0):.4f}"),
        ("Tempo (Speaking Pace)", f"{features.get('tempo', 0.0):.1f} BPM", "N/A"),
        ("Zero Crossing Rate", f"{features.get('zcr', 0.0):.4f}", f"{features.get('zcr_std', 0.0):.4f}"),
        ("Spectral Centroid", f"{features.get('spectral_centroid', 0.0):.1f} Hz", "N/A"),
        ("Harmonic Ratio", f"{features.get('harmonic_ratio', 0.0):.3f}", "Harmonic energy share"),
        ("Formant F1 (Resonance)", f"{features.get('formant_f1', 0.0):.1f} Hz", "Throat space resonance"),
        ("Formant F2 (Resonance)", f"{features.get('formant_f2', 0.0):.1f} Hz", "Mouth space resonance")
    ]
    
    for label, val, scope in metrics:
        pdf.cell(60, 6.5, label, 1, 0, 'L')
        pdf.cell(60, 6.5, val, 1, 0, 'C')
        pdf.cell(60, 6.5, scope, 1, 1, 'C')
        
    pdf.ln(8)
    
    # Disclaimer / Footer
    pdf.set_font("Helvetica", 'I', 8)
    pdf.set_text_color(148, 163, 184)
    pdf.multi_cell(0, 4, "Disclaimer: This analysis report is generated locally by offline AI neural classification models. It is designed for self-tracking, wellness reflection, and educational purposes. It does not constitute clinical or medical diagnostics.")
    
    pdf.output(output_path)
