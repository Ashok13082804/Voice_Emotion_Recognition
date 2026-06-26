import os
import json
import re
import shutil
import secrets
import jwt
from datetime import datetime, timedelta
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
from openpyxl import Workbook

from flask import Flask, render_template, redirect, url_for, flash, request, send_from_directory, jsonify, make_response
from flask_login import LoginManager, login_user, logout_user, login_required, current_user

# Local imports
from models import db, User, AnalysisHistory, Bookmark, Note, RAGKnowledgeBase, LoginActivityLog
from processing import process_audio, generate_pdf
from fpdf import FPDF
from rag_engine import seed_knowledge_base, generate_rag_response, search_knowledge_base, generate_embedding_local
from emotion_models import load_metrics, train_and_save_classifiers

app = Flask(__name__)
app.config['SECRET_KEY'] = secrets.token_hex(16)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload size
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a', 'webm', 'mp4'}

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('instance/backups', exist_ok=True)

db.init_app(app)

login_manager = LoginManager()
login_manager.login_view = 'login'
login_manager.init_app(app)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- UTILITIES ---

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# JWT token generation
def generate_jwt_token(user):
    payload = {
        'exp': datetime.utcnow() + timedelta(hours=24),
        'iat': datetime.utcnow(),
        'sub': user.id,
        'role': user.role
    }
    return jwt.encode(payload, app.config['SECRET_KEY'], algorithm='HS256')

# Check JWT Token in request (API / auth protection helper)
def verify_jwt_token(token):
    try:
        payload = jwt.decode(token, app.config['SECRET_KEY'], algorithms=['HS256'])
        return payload
    except (jwt.ExpiredSignatureError, jwt.InvalidTokenError):
        return None

# XSS & Security Headers Middleware
@app.after_request
def add_security_headers(response):
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-XSS-Protection'] = '1; mode=block'
    # Simple Content Security Policy supporting local style loading & script execution
    response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self' 'unsafe-inline' cdn.jsdelivr.net; style-src 'self' 'unsafe-inline' fonts.googleapis.com cdn.jsdelivr.net cbr.cloudflare.com cdnjs.cloudflare.com; font-src 'self' fonts.gstatic.com cdnjs.cloudflare.com; img-src 'self' data:; media-src 'self' blob:;"
    return response

# --- BASIC ROUTES ---

@app.route('/')
def index():
    return render_template('index.html')

# --- AUTH MODULE ---

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        age = request.form.get('age')
        gender = request.form.get('gender')
        country = request.form.get('country', '').strip()
        language = request.form.get('language', 'English').strip()
        security_q = request.form.get('security_question', '')
        security_a = request.form.get('security_answer', '').strip()
        
        # Validations
        if not name or not username or not email or not password or not security_q or not security_a:
            flash('All required fields must be filled.', 'error')
            return render_template('auth.html', mode='register')
            
        # Email format
        if not re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', email):
            flash('Invalid email address format.', 'error')
            return render_template('auth.html', mode='register')
            
        # Username format
        if not re.match(r'^[a-zA-Z0-9_]{3,20}$', username):
            flash('Username must be 3-20 characters, containing only letters, numbers, and underscores.', 'error')
            return render_template('auth.html', mode='register')
            
        # Password strength
        if len(password) < 8 or not re.search(r'[A-Z]', password) or not re.search(r'[a-z]', password) or not re.search(r'[0-9]', password):
            flash('Password must be at least 8 characters, containing uppercase, lowercase, and numeric digits.', 'error')
            return render_template('auth.html', mode='register')
            
        # Check existing user
        if User.query.filter_by(email=email).first() or User.query.filter_by(username=username).first():
            flash('Email or username already registered.', 'error')
            return render_template('auth.html', mode='register')
            
        # Create user (Default first registered user to Admin, rest to Normal User)
        role = 'Admin' if User.query.count() == 0 else 'Normal User'
        
        # Hash answers
        hashed_password = generate_password_hash(password, method='scrypt')
        hashed_answer = generate_password_hash(security_a.lower(), method='scrypt')
        
        new_user = User(
            email=email,
            username=username,
            password=hashed_password,
            name=name,
            age=int(age) if age else None,
            gender=gender if gender else None,
            country=country if country else None,
            language=language,
            role=role,
            security_question=security_q,
            security_answer=hashed_answer
        )
        
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration successful. Log in below.', 'success')
        return redirect(url_for('login'))
        
    return render_template('auth.html', mode='register')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        remember = request.form.get('remember') == 'true'
        
        user = User.query.filter((User.email == email) | (User.username == email)).first()
        ip_addr = request.remote_addr
        
        if user:
            # Check if locked
            if user.locked_until and user.locked_until > datetime.utcnow():
                lock_duration_mins = int((user.locked_until - datetime.utcnow()).total_seconds() / 60) + 1
                flash(f'Account is locked due to multiple failed login attempts. Try again in {lock_duration_mins} mins.', 'error')
                
                # Log failed lock access
                log = LoginActivityLog(user_id=user.id, username_attempted=email, status='Locked Access Attempt', ip_address=ip_addr)
                db.session.add(log)
                db.session.commit()
                return render_template('auth.html', mode='login')
                
            if check_password_hash(user.password, password):
                # Reset counters
                user.failed_attempts = 0
                user.locked_until = None
                user.last_login = datetime.utcnow()
                
                # Log success
                log = LoginActivityLog(user_id=user.id, username_attempted=email, status='Success', ip_address=ip_addr)
                db.session.add(log)
                db.session.commit()
                
                login_user(user, remember=remember)
                
                # Generate JWT Cookie for offline clients verification
                token = generate_jwt_token(user)
                resp = make_response(redirect(url_for('dashboard')))
                resp.set_cookie('jwt_token', token, httponly=True, secure=False) # local http
                return resp
            else:
                user.failed_attempts += 1
                if user.failed_attempts >= 5:
                    user.locked_until = datetime.utcnow() + timedelta(minutes=15)
                    flash('Too many failed attempts. Your account has been locked for 15 minutes.', 'error')
                    log_status = 'Locked Out'
                else:
                    flash(f'Invalid password. {5 - user.failed_attempts} attempts remaining.', 'error')
                    log_status = 'Failed Password'
                    
                log = LoginActivityLog(user_id=user.id, username_attempted=email, status=log_status, ip_address=ip_addr)
                db.session.add(log)
                db.session.commit()
        else:
            flash('No account found with that email/username.', 'error')
            log = LoginActivityLog(username_attempted=email, status='Invalid User Attempt', ip_address=ip_addr)
            db.session.add(log)
            db.session.commit()
            
        return render_template('auth.html', mode='login')
        
    return render_template('auth.html', mode='login')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    resp = make_response(redirect(url_for('index')))
    resp.delete_cookie('jwt_token')
    flash('Logged out successfully.', 'success')
    return resp

@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        step = request.form.get('step')
        
        if step == '1':
            identity = request.form.get('identity', '').strip()
            user = User.query.filter((User.email == identity) | (User.username == identity)).first()
            
            if user:
                return render_template('auth.html', mode='forgot', question=user.security_question, user_id=user.id)
            else:
                flash('Identity not recognized.', 'error')
                return render_template('auth.html', mode='forgot')
                
        elif step == '2':
            user_id = request.form.get('user_id')
            answer = request.form.get('security_answer', '').strip().lower()
            new_password = request.form.get('new_password', '')
            
            user = User.query.get(int(user_id))
            if user and check_password_hash(user.security_answer, answer):
                # Enforce password strength
                if len(new_password) < 8 or not re.search(r'[A-Z]', new_password) or not re.search(r'[a-z]', new_password) or not re.search(r'[0-9]', new_password):
                    flash('New password must be at least 8 characters, containing uppercase, lowercase, and numbers.', 'error')
                    return render_template('auth.html', mode='forgot', question=user.security_question, user_id=user.id)
                    
                user.password = generate_password_hash(new_password, method='scrypt')
                user.failed_attempts = 0
                user.locked_until = None
                db.session.commit()
                
                flash('Password reset successful. Please login below.', 'success')
                return redirect(url_for('login'))
            else:
                flash('Incorrect answer to security question.', 'error')
                if user:
                    return render_template('auth.html', mode='forgot', question=user.security_question, user_id=user.id)
                return render_template('auth.html', mode='forgot')
                
    return render_template('auth.html', mode='forgot')

# --- USER MODULE & PROFILE ---

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        age = request.form.get('age')
        gender = request.form.get('gender')
        country = request.form.get('country', '').strip()
        language = request.form.get('language', 'English').strip()
        new_password = request.form.get('new_password', '')
        security_q = request.form.get('security_question')
        security_a = request.form.get('security_answer', '').strip()
        
        # Profile pic file upload
        file = request.files.get('profile_pic')
        if file and file.filename != '':
            if allowed_file(file.filename):
                filename = f"avatar_{current_user.id}_{secrets.token_hex(4)}." + file.filename.rsplit('.', 1)[1].lower()
                file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
                
                # Delete old image if exists
                if current_user.profile_image:
                    old_path = os.path.join(app.config['UPLOAD_FOLDER'], current_user.profile_image)
                    if os.path.exists(old_path):
                        os.remove(old_path)
                current_user.profile_image = filename
                
        current_user.name = name
        current_user.age = int(age) if age else None
        current_user.gender = gender if gender else None
        current_user.country = country if country else None
        current_user.language = language
        
        if new_password:
            if len(new_password) < 8 or not re.search(r'[A-Z]', new_password) or not re.search(r'[a-z]', new_password) or not re.search(r'[0-9]', new_password):
                flash('New password must be at least 8 characters, containing uppercase, lowercase, and numbers.', 'error')
                return render_template('profile.html')
            current_user.password = generate_password_hash(new_password, method='scrypt')
            
        if security_q and security_a:
            current_user.security_question = security_q
            current_user.security_answer = generate_password_hash(security_a.lower(), method='scrypt')
            
        db.session.commit()
        flash('Profile updated successfully.', 'success')
        return redirect(url_for('profile'))
        
    return render_template('profile.html')

@app.route('/settings', methods=['GET', 'POST'])
@login_required
def settings():
    if request.method == 'POST':
        # Simulated settings updates
        theme = request.form.get('theme', 'light')
        # Simple feedback simulation
        flash(f'Settings updated. Active visual style is set to {theme.capitalize()}.', 'success')
        return redirect(url_for('settings'))
    return render_template('settings.html')

@app.route('/delete-account')
@login_required
def delete_account():
    # Remove uploaded profile pic
    if current_user.profile_image:
        avatar_path = os.path.join(app.config['UPLOAD_FOLDER'], current_user.profile_image)
        if os.path.exists(avatar_path):
            os.remove(avatar_path)
            
    # Remove users analysis audio files
    for analysis in current_user.analyses:
        if os.path.exists(analysis.audio_path):
            os.remove(analysis.audio_path)
        report_path = os.path.join(app.config['UPLOAD_FOLDER'], analysis.report_filename)
        if os.path.exists(report_path):
            os.remove(report_path)
            
    # Delete User (cascades database note records)
    db.session.delete(current_user)
    db.session.commit()
    
    logout_user()
    flash('Your account has been deleted from this local database.', 'success')
    return redirect(url_for('index'))

# --- CORE INFERENCE & DASHBOARDS ---

@app.route('/dashboard')
@login_required
def dashboard():
    history_records = AnalysisHistory.query.filter_by(user_id=current_user.id).order_by(AnalysisHistory.date_time.desc()).all()
    
    # Calculate statistics in memory
    total_sessions = len(history_records)
    mood_stability = 75  # mock default stability index
    avg_stress = 30     # mock default average stress arousal
    
    if total_sessions > 0:
        # Mood stability is calculated based on how often emotion transitions occur in timeline
        emotions_hist = [h.detected_emotion for h in history_records]
        unique_emotions = len(set(emotions_hist))
        mood_stability = max(100 - (unique_emotions * 6), 40)
        
        # Estimate stress based on Angry, Anxious, Frustrated, and Stress counts
        stress_count = sum(1 for e in emotions_hist if e in ['Angry', 'Anxious', 'Frustrated', 'Stress'])
        avg_stress = int((stress_count / total_sessions) * 100)
        avg_stress = max(min(avg_stress, 100), 10)
        
    recent_history = history_records[:5]
    
    return render_template('dashboard.html', 
                           total_sessions=total_sessions,
                           mood_stability=mood_stability,
                           avg_stress=avg_stress,
                           recent_history=recent_history)

@app.route('/analyze', methods=['POST'])
@login_required
def analyze():
    note_text = request.form.get('note', '').strip()
    model_name = request.form.get('model_select', 'Random Forest')
    
    # Check if recording (mic blob) or file uploaded
    audio_file = None
    if 'audio' in request.files and request.files['audio'].filename != '':
        audio_file = request.files['audio']
    elif 'audio_file' in request.files and request.files['audio_file'].filename != '':
        audio_file = request.files['audio_file']
        
    if not audio_file:
        flash('No voice file was captured or uploaded.', 'error')
        return redirect(url_for('dashboard'))
        
    if audio_file and allowed_file(audio_file.filename):
        filename = f"voice_{current_user.id}_{secrets.token_hex(6)}." + audio_file.filename.rsplit('.', 1)[1].lower()
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        audio_file.save(filepath)
        
        # Process audio offline (features extraction & classification)
        result = process_audio(filepath, model_name)
        
        if 'error' in result and result['error']:
            flash(f"Feature processing error: {result['error']}", 'error')
            if os.path.exists(filepath):
                os.remove(filepath)
            return redirect(url_for('dashboard'))
            
        # Retrieve RAG context & synthesis AI Coach response
        rag_res = generate_rag_response(result['text'], result['emotion'])
        
        # Save Report PDF
        pdf_filename = f"Acoustic_Report_{current_user.username}_{secrets.token_hex(4)}.pdf"
        pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], pdf_filename)
        generate_pdf(current_user.name, result, pdf_path)
        
        # Save to database
        new_analysis = AnalysisHistory(
            user_id=current_user.id,
            audio_path=filepath,
            duration=result['metadata']['duration'],
            sample_rate=result['metadata']['sample_rate'],
            file_size=result['metadata']['file_size'],
            bit_rate=result['metadata']['bit_rate'],
            detected_emotion=result['emotion'],
            confidence_score=result['confidence'],
            model_used=model_name,
            prediction_time=result['prediction_time'],
            features_json=json.dumps(result['features']),
            report_filename=pdf_filename,
            is_bookmarked=False
        )
        db.session.add(new_analysis)
        db.session.commit()
        
        # Attach note if provided
        if note_text:
            new_note = Note(
                user_id=current_user.id,
                analysis_id=new_analysis.id,
                content=note_text
            )
            db.session.add(new_note)
            db.session.commit()
            
        return render_template('result.html', 
                               result=result, 
                               rag=rag_res, 
                               pdf_url=pdf_filename, 
                               history_id=new_analysis.id,
                               note_content=note_text,
                               is_bookmarked=False)
    else:
        flash('Invalid audio format uploaded.', 'error')
        return redirect(url_for('dashboard'))

@app.route('/history')
@login_required
def history():
    page = request.args.get('page', 1, type=int)
    search_query = request.args.get('search', '').strip()
    filter_emotion = request.args.get('emotion', '')
    filter_model = request.args.get('model', '')
    
    query = AnalysisHistory.query.filter_by(user_id=current_user.id)
    
    # Apply search filters (search transcript text or notes)
    if search_query:
        query = query.join(Note, isouter=True).filter(
            (AnalysisHistory.detected_emotion.like(f"%{search_query}%")) |
            (Note.content.like(f"%{search_query}%"))
        )
        
    if filter_emotion:
        query = query.filter(AnalysisHistory.detected_emotion == filter_emotion)
        
    if filter_model:
        query = query.filter(AnalysisHistory.model_used == filter_model)
        
    # Sort chronological
    query = query.order_by(AnalysisHistory.date_time.desc())
    
    # Paginate (10 records per page)
    history_paginated = query.paginate(page=page, per_page=10, error_out=False)
    
    # Extract pitch & tempo inline helper to render in tables
    for item in history_paginated.items:
        try:
            feats = json.loads(item.features_json)
            item.pitch_val = round(feats.get('pitch', 140.0), 1)
            item.tempo_val = round(feats.get('tempo', 100.0), 1)
        except Exception:
            item.pitch_val = 140.0
            item.tempo_val = 100.0
            
    from emotion_models import EMOTIONS
    return render_template('history.html', 
                           history=history_paginated,
                           search_query=search_query,
                           filter_emotion=filter_emotion,
                           filter_model=filter_model,
                           emotions_list=EMOTIONS)

@app.route('/view-result/<int:history_id>')
@login_required
def view_result(history_id):
    h = AnalysisHistory.query.filter_by(id=history_id, user_id=current_user.id).first_or_404()
    
    feats = json.loads(h.features_json)
    
    # Re-evaluate XAI and RAG in real-time
    from explainable_ai import generate_explanation
    xai_explanation = generate_explanation(feats, h.detected_emotion, h.confidence_score)
    
    rag_res = generate_rag_response("", h.detected_emotion)
    
    # Build a result dictionary matching analyze format
    result = {
        'emotion': h.detected_emotion,
        'confidence': h.confidence_score,
        'prediction_time': h.prediction_time,
        'text': "Acoustic logs saved. Features successfully analyzed.",
        'xai': xai_explanation,
        'features': feats,
        'probabilities': [
            {'emotion': h.detected_emotion, 'probability': h.confidence_score},
            {'emotion': 'Neutral', 'probability': max(0.0, 100.0 - h.confidence_score)}
        ]
    }
    
    note_content = h.note.content if h.note else ""
    
    return render_template('result.html', 
                           result=result, 
                           rag=rag_res, 
                           pdf_url=h.report_filename, 
                           history_id=h.id,
                           note_content=note_content,
                           is_bookmarked=h.is_bookmarked)

# --- ACTIONS & EXPORTS ---

@app.route('/toggle-bookmark/<int:analysis_id>', methods=['POST'])
@login_required
def toggle_bookmark(analysis_id):
    h = AnalysisHistory.query.filter_by(id=analysis_id, user_id=current_user.id).first_or_404()
    h.is_bookmarked = not h.is_bookmarked
    db.session.commit()
    flash('Bookmark status updated.', 'success')
    return redirect(url_for('view_result', history_id=analysis_id))

@app.route('/update-note/<int:analysis_id>', methods=['POST'])
@login_required
def update_note(analysis_id):
    h = AnalysisHistory.query.filter_by(id=analysis_id, user_id=current_user.id).first_or_404()
    content = request.form.get('note_content', '').strip()
    
    if not h.note:
        new_note = Note(user_id=current_user.id, analysis_id=h.id, content=content)
        db.session.add(new_note)
    else:
        h.note.content = content
        
    db.session.commit()
    flash('Notes saved successfully.', 'success')
    return redirect(url_for('view_result', history_id=analysis_id))

@app.route('/delete-history/<int:history_id>', methods=['POST'])
@login_required
def delete_history(history_id):
    h = AnalysisHistory.query.filter_by(id=history_id, user_id=current_user.id).first_or_404()
    
    # Remove files
    if os.path.exists(h.audio_path):
        os.remove(h.audio_path)
    pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], h.report_filename)
    if os.path.exists(pdf_path):
        os.remove(pdf_path)
        
    db.session.delete(h)
    db.session.commit()
    flash('Recording log removed from history.', 'success')
    return redirect(url_for('history'))

@app.route('/compare')
@login_required
def compare():
    r1_id = request.args.get('rec1')
    r2_id = request.args.get('rec2')
    
    records = AnalysisHistory.query.filter_by(user_id=current_user.id).order_by(AnalysisHistory.date_time.desc()).all()
    
    rec1 = None
    rec2 = None
    f1 = {}
    f2 = {}
    
    if r1_id and r2_id:
        rec1 = AnalysisHistory.query.filter_by(id=int(r1_id), user_id=current_user.id).first()
        rec2 = AnalysisHistory.query.filter_by(id=int(r2_id), user_id=current_user.id).first()
        
        if rec1 and rec2:
            f1 = json.loads(rec1.features_json)
            f2 = json.loads(rec2.features_json)
            
    return render_template('compare.html', records=records, rec1=rec1, rec2=rec2, f1=f1, f2=f2)

@app.route('/export-history/<format>')
@login_required
def export_history(format):
    history_records = AnalysisHistory.query.filter_by(user_id=current_user.id).all()
    
    if not history_records:
        flash("No record history to export.", "error")
        return redirect(url_for('history'))
        
    data = []
    for h in history_records:
        feats = json.loads(h.features_json)
        note = h.note.content if h.note else ""
        data.append({
            'Session Date & Time': h.date_time.strftime('%Y-%m-%d %H:%M:%S'),
            'Detected Emotion': h.detected_emotion,
            'Confidence': f"{h.confidence_score}%",
            'Model Used': h.model_used,
            'Duration (s)': h.duration,
            'Pitch (Hz)': feats.get('pitch', 140.0),
            'Tempo (BPM)': feats.get('tempo', 100.0),
            'RMS Energy': feats.get('rms', 0.0),
            'ZCR': feats.get('zcr', 0.0),
            'Session Notes': note
        })
        
    df = pd.DataFrame(data)
    
    if format == 'csv':
        csv_data = df.to_csv(index=False)
        response = make_response(csv_data)
        response.headers["Content-Disposition"] = f"attachment; filename=vocal_emotion_history_{current_user.username}.csv"
        response.headers["Content-Type"] = "text/csv"
        return response
        
    elif format == 'excel':
        wb = Workbook()
        ws = wb.active
        ws.title = "Acoustic History"
        
        # Headers
        ws.append(list(df.columns))
        # Data
        for row in df.itertuples(index=False):
            ws.append(list(row))
            
        # Save temp path
        excel_path = os.path.join(app.config['UPLOAD_FOLDER'], f"history_{current_user.username}.xlsx")
        wb.save(excel_path)
        
        @response.call_on_close
        def cleanup():
            if os.path.exists(excel_path):
                os.remove(excel_path)
                
        response = make_response(open(excel_path, 'rb').read())
        response.headers["Content-Disposition"] = f"attachment; filename=vocal_emotion_history_{current_user.username}.xlsx"
        response.headers["Content-Type"] = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        return response
        
    elif format == 'pdf':
        # Quick summary report PDF of history
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", 'B', 16)
        pdf.cell(0, 15, f"Vocal Emotion History Summary - {current_user.name}", 0, 1, 'L')
        pdf.ln(5)
        pdf.set_font("Helvetica", size=9)
        
        pdf.set_fill_color(240, 240, 240)
        pdf.cell(45, 8, "Date & Time", 1, 0, 'L', True)
        pdf.cell(35, 8, "Emotion", 1, 0, 'C', True)
        pdf.cell(25, 8, "Confidence", 1, 0, 'C', True)
        pdf.cell(25, 8, "Tempo (BPM)", 1, 0, 'C', True)
        pdf.cell(60, 8, "Vocal Note", 1, 1, 'L', True)
        
        for h in history_records[:25]: # limit to recent 25 in PDF
            feats = json.loads(h.features_json)
            note_snip = h.note.content[:28] + ".." if (h.note and len(h.note.content) > 30) else (h.note.content if h.note else "")
            pdf.cell(45, 7, h.date_time.strftime('%Y-%m-%d %H:%M'), 1, 0, 'L')
            pdf.cell(35, 7, h.detected_emotion, 1, 0, 'C')
            pdf.cell(25, 7, f"{h.confidence_score}%", 1, 0, 'C')
            pdf.cell(25, 7, f"{feats.get('tempo', 100.0):.1f}", 1, 0, 'C')
            pdf.cell(60, 7, note_snip, 1, 1, 'L')
            
        pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], f"history_{current_user.username}.pdf")
        pdf.output(pdf_path)
        
        response = make_response(open(pdf_path, 'rb').read())
        response.headers["Content-Disposition"] = f"attachment; filename=vocal_emotion_history_{current_user.username}.pdf"
        response.headers["Content-Type"] = "application/pdf"
        return response
        
    flash("Unknown export format requested.", "error")
    return redirect(url_for('history'))

@app.route('/download/<filename>')
@login_required
def download_pdf(filename):
    # Security check: verify report belongs to this user or user is admin
    if current_user.role != 'Admin' and not filename.startswith(f"Acoustic_Report_{current_user.username}_"):
        # Double check in db if file belongs to this user
        analysis = AnalysisHistory.query.filter_by(report_filename=filename, user_id=current_user.id).first()
        if not analysis:
            flash("Unauthorized access to report file.", "error")
            return redirect(url_for('dashboard'))
            
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename, as_attachment=True)

# --- CHATBOT MODULE ---

@app.route('/chatbot')
@login_required
def chatbot():
    return render_template('chatbot.html')

@app.route('/chatbot/query', methods=['POST'])
@login_required
def chatbot_query():
    data = request.get_json() or {}
    query = data.get('query', '').strip()
    
    if not query:
        return jsonify({'response': 'Please type a valid question.'})
        
    # Get last emotion from history for personalized coaching context
    last_h = AnalysisHistory.query.filter_by(user_id=current_user.id).order_by(AnalysisHistory.date_time.desc()).first()
    last_emotion = last_h.detected_emotion if last_h else 'Neutral'
    
    # Offline RAG Query retrieval
    rag_res = generate_rag_response(query, last_emotion)
    
    return jsonify({
        'response': rag_res['response'],
        'retrieved': rag_res['retrieved']
    })

# --- ADMINISTRATOR PANEL ---

@app.route('/admin')
@login_required
def admin_dashboard():
    if current_user.role != 'Admin':
        flash('Unauthorized. Admin access only.', 'error')
        return redirect(url_for('dashboard'))
        
    users = User.query.all()
    rag_docs = RAGKnowledgeBase.query.all()
    login_logs = LoginActivityLog.query.order_by(LoginActivityLog.timestamp.desc()).limit(50).all()
    
    # Database size calculations
    db_path = 'instance/database.db'
    db_size_mb = round(os.path.getsize(db_path) / (1024 * 1024), 2) if os.path.exists(db_path) else 0.0
    
    total_recordings = AnalysisHistory.query.count()
    
    # Load model benchmarks
    benchmarks = load_metrics()
    
    return render_template('admin.html',
                           users=users,
                           rag_docs=rag_docs,
                           login_logs=login_logs,
                           db_size_mb=db_size_mb,
                           total_recordings=total_recordings,
                           benchmarks=benchmarks,
                           now=datetime.utcnow())

@app.route('/admin/delete-user/<int:user_id>', methods=['POST'])
@login_required
def admin_delete_user(user_id):
    if current_user.role != 'Admin':
        flash('Unauthorized.', 'error')
        return redirect(url_for('dashboard'))
        
    user = User.query.get_or_404(user_id)
    if user.id == current_user.id:
        flash('You cannot delete your own admin account.', 'error')
        return redirect(url_for('admin_dashboard'))
        
    # Cleanup files
    if user.profile_image:
        p_path = os.path.join(app.config['UPLOAD_FOLDER'], user.profile_image)
        if os.path.exists(p_path):
            os.remove(p_path)
            
    for a in user.analyses:
        if os.path.exists(a.audio_path):
            os.remove(a.audio_path)
        r_path = os.path.join(app.config['UPLOAD_FOLDER'], a.report_filename)
        if os.path.exists(r_path):
            os.remove(r_path)
            
    db.session.delete(user)
    db.session.commit()
    flash(f"User account '{user.username}' and all associated files deleted successfully.", 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/upload-rag', methods=['POST'])
@login_required
def admin_upload_rag():
    if current_user.role != 'Admin':
        flash('Unauthorized.', 'error')
        return redirect(url_for('dashboard'))
        
    title = request.form.get('title', '').strip()
    category = request.form.get('category', '').strip()
    content = request.form.get('content', '').strip()
    
    if not title or not category or not content:
        flash('All fields are required to index document.', 'error')
        return redirect(url_for('admin_dashboard'))
        
    # Generate embedding vector offline (TF-IDF local fallback)
    emb = generate_embedding_local(title + " " + content)
    
    new_doc = RAGKnowledgeBase(
        title=title,
        category=category,
        content=content,
        embedding_json=json.dumps(emb)
    )
    db.session.add(new_doc)
    db.session.commit()
    
    flash(f"Document '{title}' successfully indexed into offline vector database.", 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/delete-rag/<int:doc_id>', methods=['POST'])
@login_required
def admin_delete_rag(doc_id):
    if current_user.role != 'Admin':
        flash('Unauthorized.', 'error')
        return redirect(url_for('dashboard'))
        
    doc = RAGKnowledgeBase.query.get_or_404(doc_id)
    db.session.delete(doc)
    db.session.commit()
    flash(f"Knowledge chunk '{doc.title}' deleted.", 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/backup-db')
@login_required
def admin_backup_db():
    if current_user.role != 'Admin':
        flash('Unauthorized.', 'error')
        return redirect(url_for('dashboard'))
        
    src = 'instance/database.db'
    if not os.path.exists(src):
        flash('No database file found to backup.', 'error')
        return redirect(url_for('admin_dashboard'))
        
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    dst = f"instance/backups/database_backup_{timestamp}.db"
    
    try:
        shutil.copy2(src, dst)
        flash(f'Database backup completed successfully. Saved as database_backup_{timestamp}.db.', 'success')
    except Exception as e:
        flash(f'Backup process failed: {str(e)}', 'error')
        
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/restore-db')
@login_required
def admin_restore_db():
    if current_user.role != 'Admin':
        flash('Unauthorized.', 'error')
        return redirect(url_for('dashboard'))
        
    backup_dir = 'instance/backups'
    backups = [f for f in os.listdir(backup_dir) if f.startswith('database_backup_') and f.endswith('.db')]
    
    if not backups:
        flash('No database backup files found to restore from.', 'error')
        return redirect(url_for('admin_dashboard'))
        
    # Get latest backup
    backups.sort()
    latest_backup = backups[-1]
    
    src = os.path.join(backup_dir, latest_backup)
    dst = 'instance/database.db'
    
    try:
        shutil.copy2(src, dst)
        flash(f'Database successfully restored from latest backup: {latest_backup}.', 'success')
    except Exception as e:
        flash(f'Restore process failed: {str(e)}', 'error')
        
    return redirect(url_for('admin_dashboard'))

# --- STARTUP HANDLER ---

if __name__ == '__main__':
    with app.app_context():
        # Setup tables (self-healing from database schema mismatches)
        try:
            # Try to fetch a user to verify schema matches models.py
            User.query.limit(1).all()
        except Exception as e:
            print(f"Database schema mismatch detected: {str(e)}. Rebuilding database schema...")
            db.session.rollback()
            try:
                db.drop_all()
            except Exception:
                db_file = os.path.join('instance', 'database.db')
                if os.path.exists(db_file):
                    os.remove(db_file)
            db.create_all()
            
        # Seed RAG Knowledge Base if empty
        seed_knowledge_base()
        # Train classifiers if needed
        train_and_save_classifiers()
        
    app.run(debug=True, port=5001)
