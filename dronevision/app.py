"""
DroneVision AI - Main Flask Application
=========================================
This is the entry point of the web app. It wires together:
- User authentication (register/login/logout/forgot password)
- Image upload + preprocessing (OpenCV)
- YOLOv8 object detection + counting
- Dashboard, reports, and admin panel
- SQLite (dev) database via SQLAlchemy (switch to MySQL by changing URI)

Run with: python app.py
"""

import os
import io
import csv
from datetime import datetime

from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, session, send_file, jsonify
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy
from functools import wraps

from utils.image_processing import preprocess_image
from utils.detector import YOLODetector
from utils.report_generator import generate_pdf_report, generate_excel_report
from utils.open_vocab_detector import (
    detect_custom_objects, draw_custom_detections, get_backend_status
)

# ---------------------------------------------------------------------------
# App & Config
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config['SECRET_KEY'] = 'change-this-secret-key-in-production'

# Switch this URI to MySQL in production:
# 'mysql+pymysql://user:password@localhost/dronevision'
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(BASE_DIR, 'database', 'dronevision.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['RESULT_FOLDER'] = os.path.join(BASE_DIR, 'static', 'results')
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB max upload
app.config['ALLOWED_EXTENSIONS'] = {'jpg', 'jpeg', 'png'}

db = SQLAlchemy(app)

# Ensure required directories exist (needed before db.create_all() and
# before any file is saved, regardless of how the app is started)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'database'), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'models'), exist_ok=True)

# Load YOLOv8 model once at startup (reused for every request).
# If a custom-trained 'models/best.pt' exists, use it. Otherwise fall back
# to the pretrained YOLOv8m (COCO classes) for much better accuracy than nano.
# Medium model provides better small-object detection (ideal for overhead vehicles).
_custom_model_path = os.path.join(BASE_DIR, 'models', 'best.pt')
_model_path = _custom_model_path if os.path.exists(_custom_model_path) else 'yolov8m.pt'
detector = YOLODetector(model_path=_model_path)


# ---------------------------------------------------------------------------
# Database Models  (maps to the schema described in docs/database_schema.sql)
# ---------------------------------------------------------------------------
class User(db.Model):
    __tablename__ = 'users'
    user_id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)  # hashed
    role = db.Column(db.String(20), default='user')       # 'user' or 'admin'
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    images = db.relationship('Image', backref='owner', lazy=True)


class Image(db.Model):
    __tablename__ = 'images'
    image_id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.user_id'), nullable=False)
    image_name = db.Column(db.String(255), nullable=False)
    upload_date = db.Column(db.DateTime, default=datetime.utcnow)
    image_path = db.Column(db.String(255), nullable=False)
    result_path = db.Column(db.String(255))  # annotated image path

    detections = db.relationship('Detection', backref='image', lazy=True)


class Detection(db.Model):
    __tablename__ = 'detections'
    detection_id = db.Column(db.Integer, primary_key=True)
    image_id = db.Column(db.Integer, db.ForeignKey('images.image_id'), nullable=False)
    object_name = db.Column(db.String(100), nullable=False)
    confidence_score = db.Column(db.Float, nullable=False)
    count = db.Column(db.Integer, nullable=False)
    # 'yolov8' for the 8 trained drone classes, 'custom' for open-vocabulary
    # detections found via NVIDIA LocateAnything-3B (research/non-commercial use)
    source = db.Column(db.String(20), default='yolov8')
    detected_at = db.Column(db.DateTime, default=datetime.utcnow)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def allowed_file(filename):
    """Check file extension is jpg/jpeg/png as required by the spec."""
    return '.' in filename and \
        filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def login_required(f):
    """Decorator: block access unless a user is logged in."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to continue.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    """Decorator: block access unless the logged-in user is an admin."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if session.get('role') != 'admin':
            flash('Admin access only.', 'danger')
            return redirect(url_for('dashboard'))
        return f(*args, **kwargs)
    return decorated


# ---------------------------------------------------------------------------
# Public Pages
# ---------------------------------------------------------------------------
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']

        if User.query.filter_by(email=email).first():
            flash('Email already registered.', 'danger')
            return redirect(url_for('register'))

        hashed_pw = generate_password_hash(password)
        new_user = User(name=name, email=email, password=hashed_pw, role='user')
        db.session.add(new_user)
        db.session.commit()

        flash('Registration successful. Please log in.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            session['user_id'] = user.user_id
            session['name'] = user.name
            session['role'] = user.role
            flash('Login successful.', 'success')
            return redirect(url_for('dashboard'))

        flash('Invalid email or password.', 'danger')

    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))


@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    """
    Simplified flow: user enters email + new password.
    In production, send a tokenized reset link via email instead.
    """
    if request.method == 'POST':
        email = request.form['email']
        new_password = request.form['new_password']

        user = User.query.filter_by(email=email).first()
        if not user:
            flash('No account found with that email.', 'danger')
            return redirect(url_for('forgot_password'))

        user.password = generate_password_hash(new_password)
        db.session.commit()
        flash('Password updated. Please log in.', 'success')
        return redirect(url_for('login'))

    return render_template('forgot_password.html')


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
@app.route('/dashboard')
@login_required
def dashboard():
    user_id = session['user_id']

    total_images = Image.query.filter_by(user_id=user_id).count()

    # Sum of all object counts for this user's images
    user_image_ids = [i.image_id for i in Image.query.filter_by(user_id=user_id).all()]
    total_objects = db.session.query(db.func.sum(Detection.count)) \
        .filter(Detection.image_id.in_(user_image_ids)).scalar() or 0

    # Average confidence across all detections (proxy "accuracy" stat)
    avg_confidence = db.session.query(db.func.avg(Detection.confidence_score)) \
        .filter(Detection.image_id.in_(user_image_ids)).scalar() or 0

    # Recent detection history (last 10 images)
    recent_images = Image.query.filter_by(user_id=user_id) \
        .order_by(Image.upload_date.desc()).limit(10).all()

    # Aggregate counts per object class for charts
    class_counts = {}
    for img in Image.query.filter_by(user_id=user_id).all():
        for det in img.detections:
            class_counts[det.object_name] = class_counts.get(det.object_name, 0) + det.count

    return render_template(
        'dashboard.html',
        total_images=total_images,
        total_objects=total_objects,
        avg_confidence=round(avg_confidence * 100, 2),
        recent_images=recent_images,
        class_counts=class_counts
    )


# ---------------------------------------------------------------------------
# Upload + Detection Pipeline
# ---------------------------------------------------------------------------
@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        if 'image' not in request.files:
            flash('No file part.', 'danger')
            return redirect(url_for('upload'))

        file = request.files['image']
        if file.filename == '':
            flash('No file selected.', 'danger')
            return redirect(url_for('upload'))

        if not allowed_file(file.filename):
            flash('Only JPG, JPEG, PNG files are allowed.', 'danger')
            return redirect(url_for('upload'))

        # Optional: user can type a custom object description (e.g. "boat",
        # "solar panel", "the man in the red shirt") to search for objects
        # outside the 8 classes YOLOv8 was trained on. Blank = skip this step.
        custom_query = request.form.get('custom_object', '').strip()

        # --- Save original upload -------------------------------------
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        unique_name = f"{timestamp}_{filename}"
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
        file.save(upload_path)

        # --- Step 1: Preprocess (OpenCV) --------------------------------
        # Resize, denoise, enhance contrast -> returns path to processed image
        processed_path = preprocess_image(upload_path)

        # --- Step 2: YOLOv8 Detection + Counting ------------------------
        result_filename = f"result_{unique_name}"
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
        detections, counts = detector.detect_and_count(processed_path, result_path)

        # --- Step 2b: Optional custom/open-vocabulary detection ----------
        # Uses NVIDIA LocateAnything-3B (research/non-commercial license).
        # Only runs if the user typed something in the "custom object" box.
        # Boxes are overlaid (in magenta, dashed) on the SAME result image
        # YOLOv8 already annotated, so both sets of detections show together.
        custom_backend_used = None
        if custom_query:
            try:
                custom_result = detect_custom_objects(processed_path, custom_query)
                draw_custom_detections(
                    result_path, result_path,
                    custom_result['detections'], custom_result['label']
                )
                if custom_result['count'] > 0:
                    counts[custom_result['label']] = {
                        'count': custom_result['count'],
                        'avg_confidence': sum(
                            d.get('confidence') or 0 for d in custom_result['detections']
                        ) / custom_result['count'] if custom_result['detections'] else 0
                    }
                custom_backend_used = custom_result['backend_used']
                flash(
                    f"Custom search for '{custom_query}' found "
                    f"{custom_result['count']} match(es) "
                    f"(via {custom_backend_used} LocateAnything-3B).",
                    'info'
                )
            except (RuntimeError, ValueError) as e:
                # Don't fail the whole upload if the open-vocab model is
                # unavailable (no GPU + no internet) — just inform the user
                # and continue with the YOLOv8 results.
                flash(f"Custom object search skipped: {e}", 'warning')

        # --- Step 3: Save records to DB ----------------------------------
        new_image = Image(
            user_id=session['user_id'],
            image_name=filename,
            image_path=upload_path,
            result_path=result_path
        )
        db.session.add(new_image)
        db.session.commit()  # commit first to get image_id

        for obj_name, data in counts.items():
            is_custom = custom_query and obj_name == custom_query
            det = Detection(
                image_id=new_image.image_id,
                object_name=obj_name,
                confidence_score=data['avg_confidence'],
                count=data['count'],
                source='custom' if is_custom else 'yolov8'
            )
            db.session.add(det)
        db.session.commit()

        return redirect(url_for('results', image_id=new_image.image_id))

    # GET request: show backend availability so the user knows whether
    # the custom-object field will actually work before they try it
    backend_status = get_backend_status()
    return render_template('upload.html', backend_status=backend_status)


@app.route('/results/<int:image_id>')
@login_required
def results(image_id):
    image = Image.query.get_or_404(image_id)

    # Security: users can only view their own results unless admin
    if image.user_id != session['user_id'] and session.get('role') != 'admin':
        flash('Access denied.', 'danger')
        return redirect(url_for('dashboard'))

    detections = Detection.query.filter_by(image_id=image_id).all()
    total_objects = sum(d.count for d in detections)

    return render_template(
        'results.html',
        image=image,
        detections=detections,
        total_objects=total_objects
    )


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
@app.route('/reports')
@login_required
def reports():
    images = Image.query.filter_by(user_id=session['user_id']) \
        .order_by(Image.upload_date.desc()).all()
    return render_template('reports.html', images=images)


@app.route('/reports/export/<int:image_id>/<string:fmt>')
@login_required
def export_report(image_id, fmt):
    image = Image.query.get_or_404(image_id)
    detections = Detection.query.filter_by(image_id=image_id).all()

    if fmt == 'pdf':
        buffer = generate_pdf_report(image, detections)
        return send_file(buffer, as_attachment=True,
                          download_name=f'report_{image_id}.pdf',
                          mimetype='application/pdf')

    elif fmt == 'csv':
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(['Object', 'Count', 'Avg Confidence'])
        for d in detections:
            writer.writerow([d.object_name, d.count, f"{d.confidence_score:.2f}"])
        mem = io.BytesIO(output.getvalue().encode('utf-8'))
        return send_file(mem, as_attachment=True,
                          download_name=f'report_{image_id}.csv',
                          mimetype='text/csv')

    elif fmt == 'excel':
        buffer = generate_excel_report(image, detections)
        return send_file(buffer, as_attachment=True,
                          download_name=f'report_{image_id}.xlsx',
                          mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

    flash('Unsupported export format.', 'danger')
    return redirect(url_for('reports'))


# ---------------------------------------------------------------------------
# Admin Panel
# ---------------------------------------------------------------------------
@app.route('/admin')
@login_required
@admin_required
def admin_panel():
    users = User.query.all()
    images = Image.query.order_by(Image.upload_date.desc()).all()
    total_detections = Detection.query.count()
    return render_template('admin.html', users=users, images=images,
                            total_detections=total_detections)


@app.route('/admin/delete-user/<int:user_id>')
@login_required
@admin_required
def delete_user(user_id):
    user = User.query.get_or_404(user_id)
    db.session.delete(user)
    db.session.commit()
    flash('User deleted.', 'success')
    return redirect(url_for('admin_panel'))


# ---------------------------------------------------------------------------
# JSON API endpoints (used by Chart.js on the dashboard)
# ---------------------------------------------------------------------------
@app.route('/api/class-counts')
@login_required
def api_class_counts():
    user_id = session['user_id']
    class_counts = {}
    for img in Image.query.filter_by(user_id=user_id).all():
        for det in img.detections:
            class_counts[det.object_name] = class_counts.get(det.object_name, 0) + det.count
    return jsonify(class_counts)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    with app.app_context():
        db.create_all()

        # Create a default admin if none exists
        if not User.query.filter_by(role='admin').first():
            admin = User(
                name='Admin',
                email='admin@dronevision.ai',
                password=generate_password_hash('admin123'),
                role='admin'
            )
            db.session.add(admin)
            db.session.commit()
            print('Default admin created -> email: admin@dronevision.ai / password: admin123')

    app.run(debug=True, host='0.0.0.0', port=5000)
