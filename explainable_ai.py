import numpy as np

# Neutral baselines for speech acoustics comparison
NEUTRAL_BASELINE = {
    'pitch': 140.0,
    'tempo': 100.0,
    'zcr': 0.08,
    'energy': 0.08,
    'harmonic_ratio': 0.70,
    'formant_f1': 500.0,
    'formant_f2': 1500.0,
    'rms': 0.08
}

def generate_explanation(features, predicted_emotion, confidence):
    """
    Applies local acoustic contribution logic (SHAP-style deltas against Neutral baseline)
    to explain why a specific emotion was classified.
    """
    pitch = features.get('pitch', 140.0)
    tempo = features.get('tempo', 100.0)
    rms = features.get('rms', 0.08)
    zcr = features.get('zcr', 0.08)
    hr = features.get('harmonic_ratio', 0.70)
    f1 = features.get('formant_f1', 500.0)
    
    # Calculate feature deltas
    pitch_delta = pitch - NEUTRAL_BASELINE['pitch']
    tempo_delta = tempo - NEUTRAL_BASELINE['tempo']
    rms_delta = rms - NEUTRAL_BASELINE['rms']
    zcr_delta = zcr - NEUTRAL_BASELINE['zcr']
    hr_delta = hr - NEUTRAL_BASELINE['harmonic_ratio']
    
    # Determine dominant contributors
    contributions = []
    
    # Pitch contribution
    if abs(pitch_delta) > 20:
        importance = min(abs(pitch_delta) / 1.5, 35.0)
        direction = "elevated" if pitch_delta > 0 else "suppressed"
        contributions.append({
            'feature': 'Pitch (F0 Fundamental Frequency)',
            'importance': round(importance, 1),
            'direction': direction,
            'description': f"Vocal pitch is {direction} at {pitch:.1f} Hz (baseline is {NEUTRAL_BASELINE['pitch']:.0f} Hz), suggesting {'high arousal / excitement' if pitch_delta > 0 else 'subdued arousal / low energy'}."
        })
        
    # Energy contribution
    if abs(rms_delta) > 0.02:
        importance = min(abs(rms_delta) * 150, 30.0)
        direction = "intense / loud" if rms_delta > 0 else "soft / quiet"
        contributions.append({
            'feature': 'RMS Energy (Volume)',
            'importance': round(importance, 1),
            'direction': direction,
            'description': f"Vocal intensity is {direction} (RMS: {rms:.4f}), which strongly influences the classification towards a {'high-impact' if rms_delta > 0 else 'withdrawn / quiet'} emotional state."
        })
        
    # Tempo contribution
    if abs(tempo_delta) > 10:
        importance = min(abs(tempo_delta) / 1.2, 20.0)
        direction = "rapid" if tempo_delta > 0 else "leisurely"
        contributions.append({
            'feature': 'Speaking Tempo (Pace)',
            'importance': round(importance, 1),
            'direction': direction,
            'description': f"Speaking speed is {direction} at {tempo:.1f} BPM, matching patterns of {'high urgency / excitement' if tempo_delta > 0 else 'relaxation / sadness'}."
        })
        
    # Zero Crossing Rate contribution (indicator of raspiness / sibilance / stress)
    if abs(zcr_delta) > 0.02:
        importance = min(abs(zcr_delta) * 100, 15.0)
        direction = "harsh / noisy" if zcr_delta > 0 else "clear / soft"
        contributions.append({
            'feature': 'Zero Crossing Rate (ZCR)',
            'importance': round(importance, 1),
            'direction': direction,
            'description': f"Zero Crossing Rate is {direction} ({zcr:.4f}), signaling {'vocal friction / stress' if zcr_delta > 0 else 'smooth phonation'}."
        })
        
    # Harmonic Ratio contribution (voice purity vs breathiness/noise)
    if abs(hr_delta) > 0.05:
        importance = min(abs(hr_delta) * 80, 15.0)
        direction = "vocal resonance stability" if hr_delta > 0 else "vocal friction / breathiness"
        contributions.append({
            'feature': 'Harmonic Ratio (HR)',
            'importance': round(importance, 1),
            'direction': "high" if hr_delta > 0 else "low",
            'description': f"Harmonic purity is {'above baseline' if hr_delta > 0 else 'reduced'} (HR: {hr:.3f}), reflecting {'emotional control / clarity' if hr_delta > 0 else 'physical strain / breathiness'}."
        })
        
    # Fallback if no feature stands out significantly
    if len(contributions) == 0:
        contributions.append({
            'feature': 'Acoustic Baseline Proximity',
            'importance': 40.0,
            'direction': 'neutral',
            'description': "All acoustic dimensions align very closely with average baseline speech patterns, indicating balanced emotional neutrality."
        })
        
    # Sort contributions by importance
    contributions = sorted(contributions, key=lambda x: x['importance'], reverse=True)
    
    # Construct explanations
    summary = ""
    detailed = ""
    
    if predicted_emotion in ['Angry', 'Frustrated', 'Stress', 'Fear', 'Excited']:
        summary = f"High vocal arousal and structural tension detected in speech features."
        detailed = (
            f"The model detected high arousal characteristics. Specifically, your pitch was "
            f"{'high' if pitch_delta > 0 else 'low'} ({pitch:.1f} Hz) and vocal intensity was "
            f"{'above typical baseline' if rms_delta > 0 else 'subdued'} (RMS: {rms:.4f}). "
            f"This acoustic profile maps to high-arousal emotions (like {predicted_emotion}) with a "
            f"confidence of {confidence}%."
        )
    elif predicted_emotion in ['Sad', 'Calm', 'Bored', 'Relaxed']:
        summary = f"Subdued acoustic energy, slow speaking rate, and lowered pitch."
        detailed = (
            f"The voice pattern exhibits low arousal. Your speaking tempo was leisurely "
            f"({tempo:.1f} BPM) and energy levels were quiet (RMS: {rms:.4f}). Pitch was relatively low "
            f"({pitch:.1f} Hz). These features combine to represent states of rest, introspection, or sadness."
        )
    elif predicted_emotion in ['Happy', 'Confident']:
        summary = f"Energetic vocal stability with positive harmonic resonance."
        detailed = (
            f"Features show robust energy without harsh noise. Pitch is energetic but stable "
            f"({pitch:.1f} Hz), with a high harmonic purity ratio ({hr:.3f}) indicating clear phonation. "
            f"This profile matches high-valence, stable emotions (like {predicted_emotion})."
        )
    else: # Neutral, Disgust, etc.
        summary = f"Steady acoustic qualities near baseline averages."
        detailed = (
            f"Acoustic features demonstrate standard vocal tract dimensions. Zero crossing rate is stable "
            f"({zcr:.4f}), and pitch is centered around {pitch:.1f} Hz. There are no indications of extreme "
            f"stress or low-arousal dejection, signaling a stable, neutral state."
        )
        
    # Return structure
    return {
        'summary': summary,
        'detailed': detailed,
        'contributions': contributions
    }
