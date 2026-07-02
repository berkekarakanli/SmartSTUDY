import os
import json
import subprocess
import sys
from pathlib import Path

from flask import Flask, Response, flash, redirect, render_template, request, url_for
from flask_login import LoginManager, current_user, login_required, login_user, logout_user
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from bert_summarizer import BERTSemanticSummarizer
from dataset_loader import REPORT_DATASETS
from db import Note, User, db
from evaluation_metrics import quality_without_reference
from ml_summarizer import MLExtractiveSummarizer
from pdf_reader import extract_text_from_pdf
from question_generator import generate_study_questions
from smart_summarizer import SmartHybridSummarizer
from summarizer import TextRankSummarizer
from transformer_summarizer import TransformerSummarizer


BASE_DIR = Path(__file__).resolve().parent
TRAINING_STATUS_PATH = BASE_DIR / "models" / "training_status.json"

app = Flask(__name__, template_folder=str(BASE_DIR), static_folder=str(BASE_DIR / "static"))
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "learnai-dev-secret")
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{BASE_DIR / 'database.db'}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["UPLOAD_FOLDER"] = str(BASE_DIR / "static" / "uploads")

Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)

db.init_app(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = "Devam etmek için giriş yapmalısın."

textrank_engine = TextRankSummarizer()
ml_engine = MLExtractiveSummarizer()
smart_engine = SmartHybridSummarizer()
transformer_engine = TransformerSummarizer()
bert_engine = BERTSemanticSummarizer()


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


@app.route("/")
def index():
    return redirect(url_for("dashboard") if current_user.is_authenticated else url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = User.query.filter_by(username=request.form.get("username", "").strip()).first()
        if user and check_password_hash(user.password, request.form.get("password", "")):
            login_user(user)
            return redirect(url_for("dashboard"))
        flash("Kullanıcı adı veya şifre hatalı.")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if not username or not password:
            flash("Kullanıcı adı ve şifre zorunlu.")
        elif User.query.filter_by(username=username).first():
            flash("Bu kullanıcı adı zaten kayıtlı.")
        else:
            user = User(username=username, password=generate_password_hash(password))
            db.session.add(user)
            db.session.commit()
            flash("Kayıt tamamlandı. Şimdi giriş yapabilirsin.")
            return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))


@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():
    if request.method == "POST":
        title = request.form.get("title", "Başlıksız Not").strip() or "Başlıksız Not"
        method = request.form.get("method", "smart")
        content = request.form.get("text", "").strip()
        uploaded_file = request.files.get("file")

        if uploaded_file and uploaded_file.filename:
            filename = secure_filename(uploaded_file.filename)
            upload_path = Path(app.config["UPLOAD_FOLDER"]) / filename
            uploaded_file.save(upload_path)
            content = extract_text_from_pdf(upload_path)

        if content.startswith(("PDF metni okunamadı", "PDF içinde yeterli")):
            flash(content)
            return redirect(url_for("dashboard"))

        if not content or len(content) < 30:
            flash("Özetleme için daha uzun bir metin gir veya PDF yükle.")
            return redirect(url_for("dashboard"))

        if method == "textrank":
            summary = textrank_engine.summarize(content, title=title)
        elif method == "compare":
            summary = build_comparison_summary(content, title)
            method = "compare"
        elif method == "bert":
            summary = bert_engine.summarize(content, title=title)
            if bert_engine.used_fallback:
                method = "bert-fallback"
        elif method == "t5":
            summary = transformer_engine.summarize(content, title=title)
            if transformer_engine.used_fallback:
                method = "t5-fallback"
        elif method == "ml":
            summary = ml_engine.summarize(content, title=title)
        else:
            summary = smart_engine.summarize(content, title=title)
            method = "smart"

        questions = generate_study_questions(content, summary)
        compression_ratio = 1 - (len(summary) / max(len(content), 1))
        note = Note(
            title=title,
            original_text=content,
            summary_text=summary,
            questions_text="\n".join(questions),
            method=method,
            compression_ratio=round(max(compression_ratio, 0), 3),
            user_id=current_user.id,
        )
        db.session.add(note)
        db.session.commit()
        flash("Ders notu analiz edildi ve hafızaya kaydedildi.")

    query = request.args.get("q", "").strip()
    method_filter = request.args.get("method", "all")
    notes_query = Note.query.filter_by(user_id=current_user.id)
    if query:
        like = f"%{query}%"
        notes_query = notes_query.filter(
            db.or_(
                Note.title.ilike(like),
                Note.original_text.ilike(like),
                Note.summary_text.ilike(like),
            )
        )
    if method_filter != "all":
        notes_query = notes_query.filter(Note.method == method_filter)
    notes = notes_query.order_by(Note.id.desc()).all()
    quality_by_note = {
        note.id: quality_without_reference(note.original_text, note.summary_text)
        for note in notes
    }
    ml_model_info = read_ml_model_info()
    avg_compression = 0
    total_source_words = 0
    total_summary_words = 0
    if notes:
        avg_compression = round(sum(note.compression_ratio for note in notes) / len(notes), 3)
        total_source_words = sum(quality.get("source_words", 0) for quality in quality_by_note.values())
        total_summary_words = sum(quality.get("summary_words", 0) for quality in quality_by_note.values())
    return render_template(
        "dashboard.html",
        notes=notes,
        ml_ready=ml_engine.is_trained,
        ml_model_info=ml_model_info,
        note_count=len(notes),
        avg_compression=avg_compression,
        total_source_words=total_source_words,
        total_summary_words=total_summary_words,
        transformer_ready=transformer_engine.is_ready,
        transformer_error=transformer_engine.load_error,
        training_status=read_training_status(),
        report_datasets=read_report_datasets(),
        report_models=read_report_models(),
        quality_by_note=quality_by_note,
        query=query,
        method_filter=method_filter,
    )


@app.route("/training/start", methods=["POST"])
@login_required
def start_training():
    started = start_training_process(force=True)
    if started == "running":
        flash("Fine-tuning zaten çalışıyor.")
    elif started == "done":
        flash("Fine-tuning zaten tamamlanmış.")
    else:
        flash("Transformer fine-tuning arka planda başlatıldı.")
    return redirect(url_for("dashboard"))


@app.route("/notes/<int:note_id>/delete", methods=["POST"])
@login_required
def delete_note(note_id):
    note = Note.query.filter_by(id=note_id, user_id=current_user.id).first_or_404()
    db.session.delete(note)
    db.session.commit()
    flash("Not silindi.")
    return redirect(url_for("dashboard"))


@app.route("/notes/<int:note_id>/export")
@login_required
def export_note(note_id):
    note = Note.query.filter_by(id=note_id, user_id=current_user.id).first_or_404()
    body = build_markdown_export(note)
    filename = secure_filename(note.title or "learnai-not") or "learnai-not"
    return Response(
        body,
        mimetype="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={filename}.md"},
    )


@app.route("/notes/<int:note_id>/add-training", methods=["POST"])
@login_required
def add_note_to_training(note_id):
    global ml_engine
    note = Note.query.filter_by(id=note_id, user_id=current_user.id).first_or_404()
    add_training_sample(note)
    retrained = retrain_local_ml_model()
    if retrained:
        ml_engine = MLExtractiveSummarizer()
        flash("Bu not eğitim verisine eklendi ve yerel ML modeli yeniden eğitildi.")
    else:
        flash("Bu not eğitim verisine eklendi; model yeniden eğitilirken hata oluştu.")
    return redirect(url_for("dashboard"))


@app.route("/notes/<int:note_id>/reanalyze", methods=["POST"])
@login_required
def reanalyze_note(note_id):
    note = Note.query.filter_by(id=note_id, user_id=current_user.id).first_or_404()
    summary = smart_engine.summarize(note.original_text, title=note.title)
    questions = generate_study_questions(note.original_text, summary)
    compression_ratio = 1 - (len(summary) / max(len(note.original_text), 1))
    note.summary_text = summary
    note.questions_text = "\n".join(questions)
    note.compression_ratio = round(max(compression_ratio, 0), 3)
    note.method = "smart"
    db.session.commit()
    flash("Not yeni Smart Hybrid motoruyla tekrar analiz edildi.")
    return redirect(url_for("dashboard"))


def read_training_status():
    if not TRAINING_STATUS_PATH.exists():
        return {"state": "not_started", "message": "Fine-tuning henüz başlatılmadı."}
    try:
        with TRAINING_STATUS_PATH.open("r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {"state": "unknown", "message": "Eğitim durumu okunamadı."}


def read_ml_model_info():
    model_path = BASE_DIR / "models" / "ml_sentence_ranker.json"
    if not model_path.exists():
        return {"state": "missing"}
    try:
        with model_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        metrics = payload.get("metrics", {})
        return {
            "state": "ready",
            "model_type": payload.get("model_type", "sentence_ranker"),
            "train": metrics.get("train", metrics),
            "test": metrics.get("test", metrics),
            "total_examples": metrics.get("total_examples", metrics.get("examples", 0)),
            "split": payload.get("training_setup", {}).get("split", "train/test"),
        }
    except Exception:
        return {"state": "error"}


def read_report_models():
    return [
        {
            "section": "4.1",
            "name": "TextRank",
            "role": "Graf tabanlı çıkarımsal özetleme",
            "state": "active",
        },
        {
            "section": "4.2",
            "name": "BERT",
            "role": "Bağlamsal/semantik cümle skorlama",
            "state": "local" if bert_engine.is_ready else "fallback",
        },
        {
            "section": "4.3",
            "name": "T5",
            "role": "Text-to-text Transformer özetleme",
            "state": "local" if transformer_engine.is_ready else "fallback",
        },
    ]


def read_report_datasets():
    model_path = BASE_DIR / "models" / "ml_sentence_ranker.json"
    loaded_by_name = {}
    if model_path.exists():
        try:
            with model_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
            for dataset in payload.get("report_alignment", {}).get("datasets", []):
                loaded_by_name[dataset.get("name")] = dataset.get("loaded_examples", 0)
        except Exception:
            loaded_by_name = {}
    return [
        {
            "name": dataset["name"],
            "source": dataset["source"],
            "target": dataset["target"],
            "expected_examples": dataset["expected_examples"],
            "loaded_examples": loaded_by_name.get(dataset["name"], 0),
        }
        for dataset in REPORT_DATASETS
    ]


def write_training_status(payload):
    TRAINING_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TRAINING_STATUS_PATH.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def build_markdown_export(note):
    from evaluation_metrics import html_to_text

    questions = "\n".join(f"{index}. {q}" for index, q in enumerate(note.questions_text.splitlines(), start=1) if q)
    return (
        f"# {note.title}\n\n"
        f"## Özet\n\n{html_to_text(note.summary_text)}\n\n"
        f"## Çalışma Soruları\n\n{questions}\n\n"
        f"## Kaynak Metin\n\n{note.original_text}\n"
    )


def build_comparison_summary(content, title):
    smart = smart_engine.summarize(content, title=title)
    textrank = textrank_engine.summarize(content, title=title)
    bert = bert_engine.summarize(content, title=title)
    t5 = transformer_engine.summarize(content, title=title)
    ml = ml_engine.summarize(content, title=title)
    return (
        "<div class='comparison-summary'>"
        "<section><h4>Smart Hybrid</h4>" + smart + "</section>"
        "<section><h4>TextRank</h4>" + textrank + "</section>"
        "<section><h4>BERT Semantik</h4>" + bert + "</section>"
        "<section><h4>T5 Transformer</h4>" + t5 + "</section>"
        "<section><h4>ML</h4>" + ml + "</section>"
        "</div>"
    )


def add_training_sample(note):
    from evaluation_metrics import html_to_text

    data_path = BASE_DIR / "data" / "training_samples.json"
    with data_path.open("r", encoding="utf-8") as file:
        rows = json.load(file)
    rows.append(
        {
            "title": note.title,
            "text": note.original_text,
            "summary": html_to_text(note.summary_text),
        }
    )
    with data_path.open("w", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)


def retrain_local_ml_model():
    result = subprocess.run(
        [sys.executable, str(BASE_DIR / "train_ml_model.py")],
        cwd=str(BASE_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=60,
    )
    return result.returncode == 0


def start_training_process(force=False):
    status = read_training_status()
    model_path = BASE_DIR / "models" / "transformer_finetuned"
    if status.get("state") == "running":
        return "running"
    if model_path.exists() and not force:
        return "done"
    if status.get("state") == "done" and not force:
        return "done"

    TRAINING_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_training_status(
        {
            "state": "starting",
            "message": "Uygulama açıldığı için fine-tuning otomatik başlatılıyor...",
        }
    )
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.Popen(
        [sys.executable, str(BASE_DIR / "fine_tune_transformer_optional.py")],
        cwd=str(BASE_DIR),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return "started"


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    if os.environ.get("LEARNAI_AUTO_TRAIN", "0") == "1":
        start_training_process(force=False)
    app.run(debug=True)
