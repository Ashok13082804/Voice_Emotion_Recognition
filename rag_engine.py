import os
import json
import numpy as np
import pickle
from datetime import datetime

# Local imports
from models import db, RAGKnowledgeBase

# Seed data covering all 13 required categories
KNOWLEDGE_SEED = [
    {
        'title': 'Understanding Emotion Psychology',
        'category': 'Emotion Psychology',
        'content': (
            "Emotion psychology explains that emotions are complex states resulting in physical and mental changes. "
            "According to the James-Lange theory, emotions occur as a result of physiological reactions to events. "
            "In voice processing, pitch and amplitude correlate directly with arousal (excitement/tension) and valence (positivity/negativity). "
            "By observing variations in vocal dynamics, we can trace internal emotional transitions and learn to regulate our responses."
        )
    },
    {
        'title': 'Practical Mental Wellness Strategies',
        'category': 'Mental Wellness',
        'content': (
            "Mental wellness involves maintaining emotional balance and resilience. Practical strategies include mindfulness meditation, "
            "journaling feelings, and establishing clear boundaries. When a voice analysis detects elevated stress or sadness, "
            "incorporating deep breathing patterns (like the 4-7-8 method) can help reset the autonomic nervous system, returning you "
            "to a calm, neutral baseline."
        )
    },
    {
        'title': 'Speech Emotion Research and Vocal Cues',
        'category': 'Speech Emotion Research',
        'content': (
            "Scientific research reveals that vocal parameters are highly sensitive to physiological stress. "
            "When a speaker is angry or excited, the sympathetic nervous system increases muscle tension in the vocal folds, "
            "leading to a higher fundamental frequency (pitch) and rapid speaking rates (tempo). Conversely, sadness causes "
            "vocal tract relaxation, resulting in lower pitch, decreased energy, and breathiness."
        )
    },
    {
        'title': 'Daily Communication Tips',
        'category': 'Communication Tips',
        'content': (
            "Effective communication is about active listening and tone awareness. To improve daily interactions: "
            "1. Pay attention to your vocal pitch variance; speaking in a monotone can sound disinterested. "
            "2. Keep a steady tempo (around 100-120 BPM) to sound composed and credible. "
            "3. Take pauses before answering to demonstrate thoughtfulness and lower speaking energy."
        )
    },
    {
        'title': 'Stress Management and Breathwork',
        'category': 'Stress Management',
        'content': (
            "Managing stress requires recognizing physical triggers. Vocal fatigue and high pitch are early signs of strain. "
            "Implement somatic stress relief: inhale deeply for 4 seconds, hold for 4 seconds, exhale slowly for 6 seconds, and "
            "hold for 4 seconds (box breathing). Repeat this 5 times to stimulate the vagus nerve and reduce physiological stress."
        )
    },
    {
        'title': 'Confidence Building and Vocal Projection',
        'category': 'Confidence Building',
        'content': (
            "Confidence is reflected in speech projection and tempo. To sound more confident: "
            "1. Speak from your diaphragm, which increases RMS energy (volume) without straining your throat. "
            "2. Avoid rising pitch at the end of statements (inflection), which can sound like a question. "
            "3. Maintain a steady pitch range (around 110-140Hz for masculine tones, 160-200Hz for feminine tones)."
        )
    },
    {
        'title': 'Introduction to Behavioral Science',
        'category': 'Behavioral Science',
        'content': (
            "Behavioral science shows that our outward actions, including vocal tone, feed back into our internal emotional states. "
            "This is known as the facial feedback and vocal feedback hypothesis. Actively choosing to speak in a calm, lowered, "
            "and rhythmic voice can trick the brain into reducing cortisol levels, shifting a stressed mood into a relaxed one."
        )
    },
    {
        'title': 'Public Speaking and Audience Engagement',
        'category': 'Public Speaking',
        'content': (
            "Great public speaking relies on vocal variety. Master your pacing: "
            "1. Slow down during key arguments (80-90 BPM) to emphasize importance. "
            "2. Speed up slightly (120-130 BPM) to build excitement. "
            "3. Project with high RMS energy to fill the room, keeping your tone clear by breathing deeply from the abdomen."
        )
    },
    {
        'title': 'Developing Empathy in Relationships',
        'category': 'Relationships',
        'content': (
            "Emotional intelligence in relationships is heavily linked to vocal mirroring. Mirroring the speaking speed "
            "and soft energy of a partner facing distress establishes trust and deepens connection. "
            "Avoid raising your pitch or speaking rapidly when addressing relationship conflicts, as it triggers defensive fight-or-flight reactions."
        )
    },
    {
        'title': 'Workplace Communication and Professional Tone',
        'category': 'Workplace Communication',
        'content': (
            "In professional environments, credibility is conveyed through pitch stability and clarity. "
            "Avoid vocal fry (gravelly voice) and uptalk (inflecting upward at the end of sentences). "
            "Maintain a warm, resonant, and centered pitch with moderate speed. This signals composure, authority, and emotional stability."
        )
    },
    {
        'title': 'Unlocking Inner Motivation',
        'category': 'Motivation',
        'content': (
            "Motivation is cultivated by setting micro-goals and aligning physical energy. Speaking your goals aloud with "
            "an energetic, confident tone activates neural reward pathways. Using active language and positive framing helps "
            "reprogram unconscious self-talk, transforming a hesitant baseline into focused drive."
        )
    },
    {
        'title': 'Self Improvement and Emotional Adaptation',
        'category': 'Self Improvement',
        'content': (
            "Self-improvement requires tracking your habits and emotional baselines. By auditing your voice emotion history, "
            "you can identify specific patterns—like experiencing high stress on Monday mornings. Recognizing these anomalies "
            "allows you to adapt, schedule buffer times, and improve your baseline mood stability over time."
        )
    },
    {
        'title': 'Vocal Exercises and Speech Therapy',
        'category': 'Speech Therapy',
        'content': (
            "Speech therapy techniques help resolve vocal fatigue and strain. "
            "1. Lip trills (blowing air through relaxed lips) reduce vocal fold tension. "
            "2. Humming sounds ('Mmm-hmm') assist in finding your natural chest resonance. "
            "3. Sustaining vowel sounds (like 'Ah' or 'Oo') with a stable pitch improves vocal cord coordination and control."
        )
    }
]

class TFIDFVectorizerLocal:
    """
    A lightweight, pure-Python TF-IDF vectorizer that does not require
    external ML libraries or internet downloads, making it 100% offline reliable.
    """
    def __init__(self):
        self.vocab = {}
        self.idf = {}
        
    def _tokenize(self, text):
        # Basic lowercase word tokenizer, removing simple punctuation
        text = text.lower()
        for char in ".,!?;:()[]\"'-/":
            text = text.replace(char, " ")
        return [w for w in text.split() if len(w) > 2]
        
    def fit(self, documents):
        # 1. Build Vocabulary
        all_tokens = []
        doc_tokens = []
        for doc in documents:
            tokens = self._tokenize(doc)
            doc_tokens.append(tokens)
            all_tokens.extend(tokens)
            
        unique_tokens = sorted(list(set(all_tokens)))
        self.vocab = {token: i for i, token in enumerate(unique_tokens)}
        
        # 2. Compute IDF
        num_docs = len(documents)
        self.idf = {}
        for token in self.vocab:
            # Count docs containing token
            containing_docs = sum(1 for tokens in doc_tokens if token in tokens)
            self.idf[token] = np.log((1 + num_docs) / (1 + containing_docs)) + 1
            
    def transform(self, text):
        tokens = self._tokenize(text)
        vector = np.zeros(len(self.vocab))
        if len(tokens) == 0:
            return vector
            
        # Term Frequency
        for t in tokens:
            if t in self.vocab:
                vector[self.vocab[t]] += 1
                
        # Multiply TF by IDF
        for t in set(tokens):
            if t in self.vocab:
                idx = self.vocab[t]
                vector[idx] = vector[idx] * self.idf[t]
                
        # L2 Normalize
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector

# Global TF-IDF engine for RAG fallbacks
vectorizer = None

def get_vectorizer():
    global vectorizer
    if vectorizer is None:
        vectorizer = TFIDFVectorizerLocal()
        # Seed it with standard vocabulary of documents
        all_docs = [item['title'] + " " + item['content'] for item in KNOWLEDGE_SEED]
        vectorizer.fit(all_docs)
    return vectorizer

def generate_embedding_local(text):
    """
    Generates a TF-IDF embedding vector for the text.
    Returns: list of floats.
    """
    try:
        # Check if sentence-transformers can be used (if cached offline)
        from sentence_transformers import SentenceTransformer
        # Disable automatic downloads to prevent hanging offline
        os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['HF_HUB_OFFLINE'] = '1'
        
        # Try loading MiniLM locally
        # This will succeed if the user previously ran it and has it cached
        model = SentenceTransformer('all-MiniLM-L6-v2', local_files_only=True)
        embedding = model.encode(text)
        return embedding.tolist()
    except Exception:
        # Fallback to local TF-IDF vectorizer (guaranteed to succeed offline)
        vec = get_vectorizer()
        emb = vec.transform(text)
        return emb.tolist()

def seed_knowledge_base():
    """Seeds the database table with the default articles and their vector embeddings."""
    count = RAGKnowledgeBase.query.count()
    if count == 0:
        for doc in KNOWLEDGE_SEED:
            emb = generate_embedding_local(doc['title'] + " " + doc['content'])
            new_item = RAGKnowledgeBase(
                title=doc['title'],
                category=doc['category'],
                content=doc['content'],
                embedding_json=json.dumps(emb)
            )
            db.session.add(new_item)
        db.session.commit()

def cosine_similarity(v1, v2):
    """Computes cosine similarity between two vectors."""
    v1 = np.array(v1)
    v2 = np.array(v2)
    dot = np.dot(v1, v2)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(dot / (norm1 * norm2))

def search_knowledge_base(query_text, limit=3):
    """
    Searches the SQLite knowledge base using NumPy cosine similarity on embeddings.
    Returns list of matching document dicts with similarity scores.
    """
    query_emb = generate_embedding_local(query_text)
    
    docs = RAGKnowledgeBase.query.all()
    results = []
    
    for doc in docs:
        doc_emb = json.loads(doc.embedding_json)
        # Pad vectors if dimensions mismatch (in case embedding vector lengths differ)
        if len(query_emb) != len(doc_emb):
            # Fallback: re-encode document using local vectorizer matching query dimension
            doc_text = doc.title + " " + doc.content
            doc_emb = get_vectorizer().transform(doc_text).tolist()
            # If still mismatched, skip
            if len(query_emb) != len(doc_emb):
                continue
                
        score = cosine_similarity(query_emb, doc_emb)
        results.append({
            'id': doc.id,
            'title': doc.title,
            'category': doc.category,
            'content': doc.content,
            'score': round(score, 4)
        })
        
    # Sort by similarity descending
    results = sorted(results, key=lambda x: x['score'], reverse=True)
    return results[:limit]

def generate_rag_response(query_text, detected_emotion=None):
    """
    Retrieves documents based on query, and synthesizes an offline AI response
    acting as an emotional coach.
    """
    retrieved_docs = search_knowledge_base(query_text, limit=2)
    
    # Synthesize emotional response offline
    if len(retrieved_docs) > 0:
        best_doc = retrieved_docs[0]
        context = best_doc['content']
        category = best_doc['category']
    else:
        context = "Focus on breathing deeply and centering your focus on the present moment."
        category = "General Advice"
        
    # Generate response based on detected emotion and matching knowledge
    if detected_emotion in ['Angry', 'Frustrated', 'Stress', 'Fear', 'Anxious']:
        exercise = (
            "Breathing Exercise Recommendation: Try 4-7-8 Breathing. Inhale through your nose "
            "for 4 seconds, hold your breath for 7 seconds, and exhale slowly through your mouth "
            "for 8 seconds. Repeat 4 times to decrease heart rate and vocal fold tension."
        )
    elif detected_emotion in ['Sad', 'Bored']:
        exercise = (
            "Mental Activity Suggestion: Try the 5-4-3-2-1 Sensory Grounding. Acknowledge 5 things "
            "you can see, 4 you can touch, 3 you can hear, 2 you can smell, and 1 you can taste to "
            "gently stimulate your cognitive presence."
        )
    elif detected_emotion in ['Happy', 'Confident', 'Excited']:
        exercise = (
            "Communication Challenge: Harness your positive emotional resonance! Try to vocalize "
            "appreciation to a team member or write down three things you are grateful for today."
        )
    else:
        exercise = "Mindfulness suggestion: Take a slow deep breath, release tension in your shoulders, and speak a positive affirmation aloud."

    response = (
        f"Based on your profile and retrieved clinical knowledge from '{category}', here is your coach's guidance:\n\n"
        f"{context}\n\n"
        f"Exercise Advice:\n{exercise}\n\n"
        f"Daily Challenge: Try practicing vocal projection (humming 'Mmm-hmm') for 2 minutes today to build chest resonance."
    )
    
    return {
        'response': response,
        'retrieved': retrieved_docs,
        'exercise': exercise
    }
