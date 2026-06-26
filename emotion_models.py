import os
import json
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support, confusion_matrix

# PyTorch Imports for advanced models
import torch
import torch.nn as nn
import torch.optim as optim

EMOTIONS = [
    'Happy', 'Sad', 'Angry', 'Fear', 'Disgust', 
    'Neutral', 'Surprise', 'Calm', 'Excited', 
    'Anxious', 'Confident', 'Frustrated', 'Relaxed', 
    'Bored', 'Stress'
]

MODEL_PATH = 'instance/classifiers.pkl'
PYTORCH_MODELS_PATH = 'instance/pytorch_models.pth'

# 1. PyTorch CNN+LSTM Model Definition
class CNNLSTMClassifier(nn.Module):
    def __init__(self, input_dim=60, num_classes=15):
        super(CNNLSTMClassifier, self).__init__()
        # Input shape: (Batch, 1, 60) -> treating features as 1D sequence
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2), # -> 30
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2) # -> 15
        )
        # LSTM layer
        self.lstm = nn.LSTM(input_size=15, hidden_size=64, num_layers=1, batch_first=True, bidirectional=True)
        # Fully connected
        self.fc = nn.Sequential(
            nn.Linear(32 * 128, 64), # 32 channels * 128 (64*2 bidirectional)
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        # x shape: (Batch, 60)
        x = x.unsqueeze(1) # shape: (Batch, 1, 60)
        x = self.conv(x) # shape: (Batch, 32, 15)
        # Reshape for LSTM: (Batch, Sequence=32, Input=15)
        out, _ = self.lstm(x) # shape: (Batch, 32, 128)
        out = out.reshape(out.size(0), -1) # Flatten: (Batch, 32*128)
        logits = self.fc(out)
        return logits

# 2. PyTorch Self-Attention Transformer Classifier Definition
class SpeechTransformerClassifier(nn.Module):
    def __init__(self, input_dim=60, num_classes=15):
        super(SpeechTransformerClassifier, self).__init__()
        # Project 60-dim flat features into sequence of vectors, e.g. 5 tokens of dim 12
        self.token_dim = 12
        self.seq_len = 5
        self.projection = nn.Linear(12, 32)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64, batch_first=True, dropout=0.1)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        self.fc = nn.Sequential(
            nn.Linear(32 * 5, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        # x shape: (Batch, 60) -> Reshape to (Batch, 5, 12)
        x = x.view(-1, self.seq_len, self.token_dim)
        x = self.projection(x) # shape: (Batch, 5, 32)
        x = self.transformer(x) # shape: (Batch, 5, 32)
        # Extract self-attention weights for visualization
        x = x.reshape(x.size(0), -1) # shape: (Batch, 5*32)
        logits = self.fc(x)
        return logits

def generate_synthetic_dataset(num_samples=1000):
    """
    Generates a synthetic speech emotion feature dataset based on phonetic
    acoustic rules to initialize models offline.
    """
    np.random.seed(42)
    X = []
    y = []
    
    # 60 features layout:
    # 0-12: MFCC Mean, 13-25: MFCC Std, 26-37: Chroma Mean, 
    # 38: ZCR, 39: Centroid, 40: Rolloff, 41: Pitch, 42: Tempo, 43: HarmRatio, 44: F1, 45: F2,
    # 46-52: Contrast, 53-58: Tonnetz, 59: RMS
    
    for _ in range(num_samples):
        # Choose emotion at random
        emotion_idx = np.random.randint(0, 15)
        emotion = EMOTIONS[emotion_idx]
        
        # Base features
        features = np.random.normal(0.0, 0.5, 60)
        
        # Rule tuning:
        # Happy: pitch mid-high, tempo energetic, volume moderate, contrast higher
        if emotion == 'Happy':
            features[41] = np.random.normal(200.0, 20.0) # Pitch
            features[42] = np.random.normal(120.0, 10.0) # Tempo
            features[59] = np.random.normal(0.12, 0.02)  # RMS
            features[43] = np.random.normal(0.75, 0.05)  # Harmonic ratio (clear voice)
            
        # Sad: pitch low, tempo slow, volume very low, pitch std low
        elif emotion == 'Sad':
            features[41] = np.random.normal(100.0, 10.0)
            features[42] = np.random.normal(75.0, 8.0)
            features[59] = np.random.normal(0.02, 0.005)
            features[43] = np.random.normal(0.60, 0.05)
            
        # Angry: pitch high, tempo fast, volume high, ZCR high
        elif emotion == 'Angry':
            features[41] = np.random.normal(250.0, 30.0)
            features[42] = np.random.normal(140.0, 15.0)
            features[59] = np.random.normal(0.28, 0.05)
            features[38] = np.random.normal(0.15, 0.03)  # ZCR (raspy, harsh)
            features[43] = np.random.normal(0.40, 0.05)  # low harmonic ratio (harsh noise)
            
        # Fear: pitch very high, tempo fast, volume low-mid (shaky), ZCR mid-high
        elif emotion == 'Fear':
            features[41] = np.random.normal(280.0, 40.0)
            features[42] = np.random.normal(135.0, 12.0)
            features[59] = np.random.normal(0.06, 0.01)
            features[38] = np.random.normal(0.12, 0.02)
            
        # Disgust: pitch low, tempo slow, volume moderate-low
        elif emotion == 'Disgust':
            features[41] = np.random.normal(110.0, 15.0)
            features[42] = np.random.normal(85.0, 10.0)
            features[59] = np.random.normal(0.07, 0.02)
            
        # Neutral: standard intermediate statistics
        elif emotion == 'Neutral':
            features[41] = np.random.normal(140.0, 10.0)
            features[42] = np.random.normal(100.0, 5.0)
            features[59] = np.random.normal(0.08, 0.01)
            features[43] = np.random.normal(0.70, 0.03)
            
        # Surprise: pitch very high, tempo fast, high ZCR
        elif emotion == 'Surprise':
            features[41] = np.random.normal(300.0, 30.0)
            features[42] = np.random.normal(130.0, 10.0)
            features[59] = np.random.normal(0.18, 0.03)
            features[38] = np.random.normal(0.18, 0.04)
            
        # Calm: pitch low-mid, tempo slow-mid, volume low, pitch std very low
        elif emotion == 'Calm':
            features[41] = np.random.normal(120.0, 8.0)
            features[42] = np.random.normal(85.0, 6.0)
            features[59] = np.random.normal(0.04, 0.008)
            features[43] = np.random.normal(0.80, 0.02) # Very harmonic/stable
            
        # Excited: pitch high, tempo fast, volume high, harmonic ratio high
        elif emotion == 'Excited':
            features[41] = np.random.normal(240.0, 25.0)
            features[42] = np.random.normal(145.0, 12.0)
            features[59] = np.random.normal(0.25, 0.04)
            features[43] = np.random.normal(0.75, 0.04)
            
        # Anxious: pitch high, tempo fast, RMS low (shaky whisper/pant)
        elif emotion == 'Anxious':
            features[41] = np.random.normal(230.0, 35.0)
            features[42] = np.random.normal(130.0, 15.0)
            features[59] = np.random.normal(0.04, 0.01)
            
        # Confident: pitch mid-low (projecting warmth), tempo steady, RMS moderate, harmonic high
        elif emotion == 'Confident':
            features[41] = np.random.normal(130.0, 12.0)
            features[42] = np.random.normal(95.0, 6.0)
            features[59] = np.random.normal(0.15, 0.02)
            features[43] = np.random.normal(0.78, 0.03)
            
        # Frustrated: pitch mid-high, tempo variable, RMS high, harmonic ratio low
        elif emotion == 'Frustrated':
            features[41] = np.random.normal(190.0, 25.0)
            features[42] = np.random.normal(115.0, 15.0)
            features[59] = np.random.normal(0.20, 0.04)
            features[43] = np.random.normal(0.45, 0.05)
            
        # Relaxed: pitch low-mid, tempo slow, RMS low, high harmonics
        elif emotion == 'Relaxed':
            features[41] = np.random.normal(115.0, 8.0)
            features[42] = np.random.normal(80.0, 5.0)
            features[59] = np.random.normal(0.05, 0.01)
            features[43] = np.random.normal(0.78, 0.02)
            
        # Bored: pitch low, tempo very slow, RMS low, flat spectrum
        elif emotion == 'Bored':
            features[41] = np.random.normal(105.0, 8.0)
            features[42] = np.random.normal(70.0, 5.0)
            features[59] = np.random.normal(0.03, 0.005)
            
        # Stress: pitch high, tempo fast, RMS moderate, low harmonics (tense/harsh vocal fold vibration)
        elif emotion == 'Stress':
            features[41] = np.random.normal(220.0, 30.0)
            features[42] = np.random.normal(125.0, 15.0)
            features[59] = np.random.normal(0.18, 0.03)
            features[43] = np.random.normal(0.48, 0.06)
            
        X.append(features)
        y.append(emotion_idx)
        
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

def train_and_save_classifiers():
    """
    Fits and saves SVM, Random Forest, MLP (deep), and PyTorch models (CNNLSTM & Transformer)
    locally to secure offline usage. Saves metrics.
    """
    os.makedirs('instance', exist_ok=True)
    X, y = generate_synthetic_dataset(1200)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 1. Scikit-Learn Classifiers
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    svm = SVC(probability=True, kernel='rbf', C=5.0, random_state=42)
    svm.fit(X_train, y_train)
    
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600, random_state=42)
    mlp.fit(X_train, y_train)
    
    # Save Scikit-Learn classifiers
    classifiers = {
        'Random Forest': rf,
        'SVM': svm,
        'Deep Neural Network (MLP)': mlp
    }
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(classifiers, f)
        
    # 2. PyTorch models training (CNN+LSTM & Transformer)
    # Convert data to tensors
    tensor_x_train = torch.tensor(X_train, dtype=torch.float32)
    tensor_y_train = torch.tensor(y_train, dtype=torch.long)
    tensor_x_test = torch.tensor(X_test, dtype=torch.float32)
    tensor_y_test = torch.tensor(y_test, dtype=torch.long)
    
    cnn_lstm = CNNLSTMClassifier(input_dim=60, num_classes=15)
    transformer = SpeechTransformerClassifier(input_dim=60, num_classes=15)
    
    # Simple training loop for cnn_lstm (15 epochs is plenty for synthetic patterns)
    optimizer_cl = optim.Adam(cnn_lstm.parameters(), lr=0.005)
    optimizer_tr = optim.Adam(transformer.parameters(), lr=0.002)
    criterion = nn.CrossEntropyLoss()
    
    # Train CNN-LSTM
    cnn_lstm.train()
    for epoch in range(15):
        optimizer_cl.zero_grad()
        outputs = cnn_lstm(tensor_x_train)
        loss = criterion(outputs, tensor_y_train)
        loss.backward()
        optimizer_cl.step()
        
    # Train Transformer
    transformer.train()
    for epoch in range(15):
        optimizer_tr.zero_grad()
        outputs = transformer(tensor_x_train)
        loss = criterion(outputs, tensor_y_train)
        loss.backward()
        optimizer_tr.step()
        
    # Save PyTorch states
    torch.save({
        'cnn_lstm_state_dict': cnn_lstm.state_dict(),
        'transformer_state_dict': transformer.state_dict()
    }, PYTORCH_MODELS_PATH)
    
    # Generate test metrics for Dashboard Benchmarking
    metrics = {}
    
    # Sklearn metrics
    for name, clf in classifiers.items():
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        p, r, f1, _ = precision_recall_fscore_support(y_test, preds, average='weighted')
        cm = confusion_matrix(y_test, preds).tolist()
        metrics[name] = {
            'accuracy': float(acc),
            'precision': float(p),
            'recall': float(r),
            'f1': float(f1),
            'confusion_matrix': cm
        }
        
    # PyTorch evaluation
    cnn_lstm.eval()
    transformer.eval()
    with torch.no_grad():
        cl_outputs = cnn_lstm(tensor_x_test)
        cl_preds = torch.argmax(cl_outputs, dim=1).numpy()
        cl_acc = accuracy_score(y_test, cl_preds)
        cl_p, cl_r, cl_f1, _ = precision_recall_fscore_support(y_test, cl_preds, average='weighted')
        cl_cm = confusion_matrix(y_test, cl_preds).tolist()
        metrics['CNN + LSTM Hybrid'] = {
            'accuracy': float(cl_acc),
            'precision': float(cl_p),
            'recall': float(cl_r),
            'f1': float(cl_f1),
            'confusion_matrix': cl_cm
        }
        
        tr_outputs = transformer(tensor_x_test)
        tr_preds = torch.argmax(tr_outputs, dim=1).numpy()
        tr_acc = accuracy_score(y_test, tr_preds)
        tr_p, tr_r, tr_f1, _ = precision_recall_fscore_support(y_test, tr_preds, average='weighted')
        tr_cm = confusion_matrix(y_test, tr_preds).tolist()
        metrics['Transformer Speech Encoder'] = {
            'accuracy': float(tr_acc),
            'precision': float(tr_p),
            'recall': float(tr_r),
            'f1': float(tr_f1),
            'confusion_matrix': tr_cm
        }
        
    # Save metrics to json file
    with open('instance/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)

def load_metrics():
    """Loads saved model benchmarks."""
    metrics_path = 'instance/metrics.json'
    if not os.path.exists(metrics_path):
        train_and_save_classifiers()
    with open(metrics_path, 'r') as f:
        return json.load(f)

def predict_emotion(flat_vector, model_name='Random Forest'):
    """
    Classifies a flat acoustic feature vector using the selected model.
    Returns: { 'emotion': str, 'confidence': float, 'probabilities': [ (emotion, prob)... ] }
    """
    # Verify models exist
    if not os.path.exists(MODEL_PATH) or not os.path.exists(PYTORCH_MODELS_PATH):
        train_and_save_classifiers()
        
    flat_vector = np.array(flat_vector, dtype=np.float32).reshape(1, -1)
    
    # Sklearn models
    if model_name in ['Random Forest', 'SVM', 'Deep Neural Network (MLP)']:
        with open(MODEL_PATH, 'rb') as f:
            clfs = pickle.load(f)
        clf = clfs.get(model_name)
        if clf is None:
            # Fallback to RF
            clf = clfs['Random Forest']
            model_name = 'Random Forest'
            
        prob_vector = clf.predict_proba(flat_vector)[0]
        
    # PyTorch models
    elif model_name in ['CNN + LSTM Hybrid', 'Transformer Speech Encoder']:
        tensor_x = torch.tensor(flat_vector, dtype=torch.float32)
        
        # Load weights
        checkpoint = torch.load(PYTORCH_MODELS_PATH)
        
        if model_name == 'CNN + LSTM Hybrid':
            net = CNNLSTMClassifier(input_dim=60, num_classes=15)
            net.load_state_dict(checkpoint['cnn_lstm_state_dict'])
        else:
            net = SpeechTransformerClassifier(input_dim=60, num_classes=15)
            net.load_state_dict(checkpoint['transformer_state_dict'])
            
        net.eval()
        with torch.no_grad():
            logits = net(tensor_x)
            probs = torch.softmax(logits, dim=1).numpy()[0]
        prob_vector = probs
    else:
        # Default fallback
        return predict_emotion(flat_vector, 'Random Forest')
        
    # Find prediction
    pred_idx = int(np.argmax(prob_vector))
    emotion = EMOTIONS[pred_idx]
    confidence = float(np.max(prob_vector) * 100.0)
    
    # Sort top 5 predictions
    sorted_indices = np.argsort(prob_vector)[::-1]
    top_predictions = []
    for idx in sorted_indices[:5]:
        top_predictions.append({
            'emotion': EMOTIONS[int(idx)],
            'probability': float(prob_vector[int(idx)] * 100.0)
        })
        
    return {
        'emotion': emotion,
        'confidence': round(confidence, 2),
        'probabilities': top_predictions
    }
