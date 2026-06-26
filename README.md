# VoxSentient AI - Voice Emotion Intelligence Web Application

A production-grade, 100% offline Speech Emotion Recognition (SER) web application built using Python, Flask, SQLite, Librosa, NumPy, and Scikit-Learn. The application extracts 14 specialized acoustic features from recorded or uploaded audio and classifies the speaker's state into one of 15 emotions using local machine learning models (Random Forest, SVM, Deep MLP, PyTorch CNN+LSTM, and PyTorch Transformers). It includes a local Retrieval Augmented Generation (RAG) chatbot and coach.

---

## 🚀 One-Line Command Setup & Run (From Scratch)

Paste the appropriate command below into your terminal from the project root directory. This command will **automatically re-create a clean virtual environment, install all required dependencies, run the test suite, and launch the web server**:

### macOS & Linux
```bash
python3 -m venv --system-site-packages --clear venv && source venv/bin/activate && pip install librosa PyJWT fpdf openpyxl SpeechRecognition && python test_features.py && python app.py
```

### Windows
```cmd
python -m venv --system-site-packages --clear venv && venv\Scripts\activate && pip install librosa PyJWT fpdf openpyxl SpeechRecognition && python test_features.py && python app.py
```

*The application will boot on **http://127.0.0.1:5001**.*

---

## Manual Installation Guide

If you prefer to run the setup steps individually:

### 1. Recreate the Virtual Environment
Re-create the virtual environment using system site packages (enables fast loading of heavy pre-installed binaries like PyTorch and Sentence Transformers):
```bash
python3 -m venv --system-site-packages --clear venv
```

### 2. Activate the Virtual Environment
- **macOS / Linux**:
  ```bash
  source venv/bin/activate
  ```
- **Windows**:
  ```cmd
  venv\Scripts\activate
  ```

### 3. Install Dependencies
Install the required packages in your active virtual environment:
```bash
pip install librosa PyJWT fpdf openpyxl SpeechRecognition
```

### 4. Run Verification Suite
Run the internal verification test to ensure acoustic feature extraction, classifier models, and local query embeddings function correctly:
```bash
python test_features.py
```

### 5. Launch the Web Application
```bash
python app.py
```

---

## System Architecture

The platform is designed with a modular, offline-first layout:

```mermaid
graph TD
    A[Microphone / File Upload] --> B[Audio Preprocessing]
    B --> C[Acoustic Feature Extraction]
    C -->|60-dim feature vector| D[Local Classifiers RF/SVM/PyTorch]
    D -->|Emotion & Confidence| E[Explainable AI Reasoning]
    D -->|Primary Emotion State| F[RAG Coach Retriever]
    F -->|Local Knowledge Base| G[AI Coach Wellness Synthesis]
    E --> H[Web Dashboard UI]
    G --> H
```

### Modular Components:
1. **`app.py`**: Flask server coordinates routes, secure authentication forms, JWT cookie generation, login locks, history logs, CSV/Excel/PDF exports, and Admin controls.
2. **`models.py`**: Database schemas for users, bookmarks, activity logs, notes, RAG documents, and history.
3. **`processing.py`**: Handles sampling (16kHz), pre-emphasis filtering noise reduction, VAD silence trimming, and 14 Librosa feature extractions.
4. **`emotion_models.py`**: Implementation of Random Forest, SVM, Deep MLP, CNN-LSTM, and Transformer classifiers trained on start with a synthetic feature seeder.
5. **`explainable_ai.py`**: Computes feature variances (F0 Pitch, Tempo, RMS, ZCR, Harmonics) compared to a Neutral speech baseline.
6. **`rag_engine.py`**: NumPy cosine similarity vector database matching queries against seeded clinical mental health and public speaking articles.

---

## User Roles & Login Info

### Default credentials:
- **Admin User**: `admin@voice.ai` / `Admin123!` (or register the first user, who automatically inherits the Admin role).
- **Normal User**: Register a new account via the UI, configure age, gender, language, and custom forgot password questions.

---

## Future Scalability

1. **Local LLM Integration**: Incorporate a local ONNX/llama.cpp model (like Llama-3-8B-Instruct-Q4) to replace the template synthesizers with full semantic chatbot responses.
2. **Real-time Live Audio Processing**: Upgrade visualizer to pull AudioWorklets in WebAudio API, running chunk-by-chunk windowing classifications in real-time.
3. **Speaker Identification**: Implement d-vector speaker embeddings to distinguish between different speakers using local neural networks.
