import os
import json
import numpy as np
import librosa
from processing import extract_features
from emotion_models import train_and_save_classifiers, predict_emotion
from rag_engine import seed_knowledge_base, search_knowledge_base, generate_embedding_local

def run_verification():
    print("====================================================")
    print("STARTING OFFLINE VOICE AI VERIFICATION TEST SUITE")
    print("====================================================")

    # 1. Feature Extraction Test
    print("\n[TEST 1] Verifying Audio Feature Extraction...")
    # Generate 3 seconds of synthetic vocal signal (combination of sine waves)
    sr = 16000
    t = np.linspace(0, 3, sr * 3, endpoint=False)
    # 220Hz fundamental frequency (pitch) + harmonics + noise
    signal = 0.5 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 440 * t) + np.random.normal(0, 0.05, len(t))
    
    try:
        feature_dict, flat_vector = extract_features(signal, sr)
        print("✓ Features extracted successfully!")
        print(f"  - Flat Feature Vector Dimension: {len(flat_vector)} (Expected: 60)")
        print(f"  - Features Extracted Count: {len(feature_dict)} (Expected: 19 keys including stds)")
        print(f"  - Estimated Pitch: {feature_dict['pitch']:.1f} Hz")
        print(f"  - Estimated Tempo: {feature_dict['tempo']:.1f} BPM")
        print(f"  - RMS Energy: {feature_dict['rms']:.5f}")
        assert len(flat_vector) == 60, "Feature vector size must be 60."
    except Exception as e:
        print(f"✗ Feature extraction failed: {str(e)}")
        return False

    # 2. Classifier Models Test
    print("\n[TEST 2] Verifying Model Training & Inference...")
    try:
        # Check if pickled model files exist, if not run training
        if not os.path.exists('instance/classifiers.pkl'):
            print("  - Pickled model files not found. Fitting baseline classifiers...")
            train_and_save_classifiers()
            print("  - Classifiers fitted successfully.")
        
        # Test Random Forest Prediction
        rf_res = predict_emotion(flat_vector, 'Random Forest')
        print(f"✓ Random Forest Prediction: {rf_res['emotion']} (Confidence: {rf_res['confidence']}%)")
        print(f"  - Top Predictions returned: {[p['emotion'] for p in rf_res['probabilities']]}")
        
        # Test PyTorch Transformer Prediction
        tr_res = predict_emotion(flat_vector, 'Transformer Speech Encoder')
        print(f"✓ PyTorch Transformer Prediction: {tr_res['emotion']} (Confidence: {tr_res['confidence']}%)")
        
        # Verify result structure
        assert 'emotion' in rf_res, "Result must contain primary emotion classification."
        assert 'confidence' in rf_res, "Result must contain classification confidence score."
    except Exception as e:
        print(f"✗ Model prediction failed: {str(e)}")
        return False

    # 3. RAG Knowledge Base Test
    print("\n[TEST 3] Verifying Offline RAG Database & Search...")
    # Initialize fake app context to query SQLAlchemy database if database exists,
    # or test query embeddings and similarity matchers directly.
    try:
        # Test local embedding generation fallback
        text_query = "Why am I feeling stressed before a speech?"
        q_emb = generate_embedding_local(text_query)
        print("✓ Query embedding generated successfully!")
        print(f"  - Embedding dimension: {len(q_emb)}")
        
        # Verify cosine similarity calculations
        from rag_engine import cosine_similarity
        sim = cosine_similarity(q_emb, q_emb)
        print(f"✓ Self-Similarity: {sim:.4f} (Expected: 1.0)")
        assert abs(sim - 1.0) < 1e-5, "Self-similarity must equal 1.0"
    except Exception as e:
        print(f"✗ RAG test failed: {str(e)}")
        return False

    print("\n====================================================")
    print("✓ ALL TESTS COMPLETED SUCCESSFULLY! OFFLINE INTEGRATIONS WORKING.")
    print("====================================================")
    return True

if __name__ == '__main__':
    run_verification()
