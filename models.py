from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(100), unique=True, nullable=False)
    username = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    name = db.Column(db.String(100), nullable=False)
    age = db.Column(db.Integer, nullable=True)
    gender = db.Column(db.String(50), nullable=True)
    country = db.Column(db.String(100), nullable=True)
    language = db.Column(db.String(50), nullable=True, default='English')
    created_date = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime, nullable=True)
    profile_image = db.Column(db.String(255), nullable=True)
    role = db.Column(db.String(20), default='Normal User')  # Admin or Normal User
    
    # Security question for forgot password (offline)
    security_question = db.Column(db.String(255), nullable=False)
    security_answer = db.Column(db.String(255), nullable=False)
    
    # Account security
    failed_attempts = db.Column(db.Integer, default=0)
    locked_until = db.Column(db.DateTime, nullable=True)
    
    # Relationships
    analyses = db.relationship('AnalysisHistory', backref='user', cascade='all, delete-orphan', lazy=True)
    bookmarks = db.relationship('Bookmark', backref='user', cascade='all, delete-orphan', lazy=True)
    notes = db.relationship('Note', backref='user', cascade='all, delete-orphan', lazy=True)
    login_logs = db.relationship('LoginActivityLog', backref='user', cascade='all, delete-orphan', lazy=True)

class AnalysisHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    date_time = db.Column(db.DateTime, default=datetime.utcnow)
    audio_path = db.Column(db.String(255), nullable=False)
    duration = db.Column(db.Float, nullable=False)
    sample_rate = db.Column(db.Integer, nullable=False)
    file_size = db.Column(db.Integer, nullable=False)
    bit_rate = db.Column(db.Float, nullable=False)
    detected_emotion = db.Column(db.String(50), nullable=False)
    confidence_score = db.Column(db.Float, nullable=False)
    model_used = db.Column(db.String(50), nullable=False)
    prediction_time = db.Column(db.Float, nullable=False)  # in seconds
    features_json = db.Column(db.Text, nullable=False)  # JSON string of all extracted features
    report_filename = db.Column(db.String(255), nullable=False)
    is_bookmarked = db.Column(db.Boolean, default=False)
    
    # Relationships
    note = db.relationship('Note', backref='analysis', uselist=False, cascade='all, delete-orphan')

class Bookmark(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    analysis_id = db.Column(db.Integer, db.ForeignKey('analysis_history.id'), nullable=False)
    created_date = db.Column(db.DateTime, default=datetime.utcnow)

class Note(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    analysis_id = db.Column(db.Integer, db.ForeignKey('analysis_history.id'), nullable=False)
    content = db.Column(db.Text, nullable=False)
    updated_date = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class RAGKnowledgeBase(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(255), nullable=False)
    category = db.Column(db.String(100), nullable=False)  # e.g., Mental Wellness, Public Speaking
    content = db.Column(db.Text, nullable=False)
    embedding_json = db.Column(db.Text, nullable=False)  # JSON representation of the embedding float vector
    created_date = db.Column(db.DateTime, default=datetime.utcnow)

class LoginActivityLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)  # Null if username doesn't exist
    username_attempted = db.Column(db.String(100), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    status = db.Column(db.String(50), nullable=False)  # Success or Failed
    ip_address = db.Column(db.String(45), nullable=True)
