"""
تطبيق ويب (Flask) لتنفيذ المهمة كاملة من المتصفح:

    الصفحة الرئيسية  : رفع صورة وتصنيفها مع عرض نسبة كل كلاس
    صفحة التدريب     : تشغيل تدريب الموديل ومتابعة السجل مباشرة
    صفحة التقييم     : تقييم الموديل على صور مجلد test_images

طريقة التشغيل:
    python app.py

ثم افتحي المتصفح على العنوان:
    http://127.0.0.1:5000
"""

import os
import re
import sys
import subprocess
import threading
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")            # للرسم وحفظ الصور بدون فتح نوافذ
import matplotlib.pyplot as plt
from PIL import Image
from flask import Flask, render_template, request, jsonify, send_from_directory

# نستفيد من نفس الدوال الموجودة في predict.py بدل إعادة كتابتها
from predict import load_my_model, load_labels, prepare_image, MODEL_PATH, LABELS_PATH

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join("static", "uploads")
TEST_FOLDER = "test_images"
REPORTS_FOLDER = "screenshots"          # مجلد حفظ المخرجات تلقائياً
CURVES_IMAGE = os.path.join(REPORTS_FOLDER, "training_curves.png")
ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORTS_FOLDER, exist_ok=True)


# ------------------------- تحميل الموديل -------------------------

# نحمّل الموديل مرة واحدة فقط ونحتفظ به في الذاكرة (التحميل بطيء نسبياً)
model = None
labels = []


def get_model():
    """يحمّل الموديل عند أول استخدام فقط."""
    global model, labels

    if model is None:
        if not os.path.exists(MODEL_PATH):
            return None, []
        model = load_my_model()
        labels = load_labels()

    return model, labels


def reset_model():
    """ينسى الموديل القديم ليُعاد تحميله بعد التدريب."""
    global model, labels
    model = None
    labels = []


def model_info():
    """معلومات تُعرض في الصفحة الرئيسية."""
    if not os.path.exists(MODEL_PATH):
        return {"exists": False}

    _, class_names = get_model()
    size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    modified = datetime.fromtimestamp(os.path.getmtime(MODEL_PATH))

    return {
        "exists": True,
        "classes": class_names,
        "count": len(class_names),
        "size": "{:.1f}".format(size_mb),
        "date": modified.strftime("%Y-%m-%d %H:%M"),
    }


def predict_image(image_path):
    """يرجع قائمة (اسم الكلاس، النسبة) مرتّبة من الأعلى للأقل."""
    current_model, class_names = get_model()
    predictions = current_model.predict(prepare_image(image_path), verbose=0)[0]

    results = [(name, round(float(score) * 100, 2))
               for name, score in zip(class_names, predictions)]
    results.sort(key=lambda item: item[1], reverse=True)

    return results


# ------------------------- حفظ المخرجات تلقائياً -------------------------
# كل عملية في التطبيق تحفظ نتيجتها في مجلد screenshots كنص وكصورة PNG
# جاهزة للاستخدام في التقرير.

def timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def save_prediction_report(image_path, results, original_name):
    """يحفظ نتيجة التنبؤ كصورة PNG وكسطر في ملف نصي."""
    best_name, best_score = results[0]

    # 1) الملف النصي (يُضاف إليه في كل مرة)
    text_path = os.path.join(REPORTS_FOLDER, "web_predictions_log.txt")
    with open(text_path, "a", encoding="utf-8") as file:
        file.write("[{}] {}\n".format(timestamp(), original_name))
        file.write("  Prediction : {}  ({:.2f}%)\n".format(best_name, best_score))
        for name, score in results:
            file.write("    - {:<15} {:.2f}%\n".format(name, score))
        file.write("\n")

    # 2) صورة PNG: الصورة على اليسار ورسم النسب على اليمين
    figure, (image_axis, chart_axis) = plt.subplots(
        1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1, 1.4]})

    image_axis.imshow(Image.open(image_path).convert("RGB"))
    image_axis.axis("off")
    image_axis.set_title("Input Image", fontsize=11, fontweight="bold")

    names = [name for name, _ in results][::-1]
    scores = [score for _, score in results][::-1]
    colors = ["#12b886" if score == max(scores) else "#3b5bdb" for score in scores]

    bars = chart_axis.barh(names, scores, color=colors, height=0.6)
    chart_axis.set_xlim(0, 100)
    chart_axis.set_xlabel("Confidence (%)", fontsize=10)
    chart_axis.set_title("Prediction: {}  ({:.2f}%)".format(best_name, best_score),
                         fontsize=11, fontweight="bold")
    chart_axis.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9)
    chart_axis.spines[["top", "right"]].set_visible(False)

    figure.suptitle("Image Classification Result  -  " + timestamp(), fontsize=9, color="#6b7793")
    figure.tight_layout()
    figure.savefig(os.path.join(REPORTS_FOLDER, "web_prediction_result.png"), dpi=130)
    plt.close(figure)


def save_evaluation_report(rows, summary, total, correct, accuracy):
    """يحفظ نتيجة التقييم كصورة PNG وكملف نصي."""
    # 1) الملف النصي
    text_path = os.path.join(REPORTS_FOLDER, "web_evaluation_output.txt")
    with open(text_path, "w", encoding="utf-8") as file:
        file.write("Model Evaluation Report - {}\n".format(timestamp()))
        file.write("=" * 55 + "\n\n")

        for row in rows:
            file.write("  {:<12} {:<10} -> {:<12} {:>7.2f}%  {}\n".format(
                row["true"], row["file"], row["predicted"], row["confidence"],
                "correct" if row["correct"] else "WRONG"))

        file.write("\n" + "=" * 55 + "\n")
        file.write("Total images   : {}\n".format(total))
        file.write("Correct        : {}\n".format(correct))
        file.write("Accuracy       : {:.2f}%\n".format(accuracy))
        file.write("=" * 55 + "\n\nAccuracy per class:\n")

        for item in summary:
            file.write("  - {:<15} {}/{}  ({:.2f}%)\n".format(
                item["name"], item["correct"], item["total"], item["accuracy"]))

    # 2) صورة PNG: رسم دقة كل كلاس
    figure, axis = plt.subplots(figsize=(9, 4.5))

    names = [item["name"] for item in summary]
    values = [item["accuracy"] for item in summary]
    colors = ["#12b886" if value >= 80 else "#f08c00" if value >= 50 else "#e03131"
              for value in values]

    bars = axis.bar(names, values, color=colors, width=0.55)
    axis.set_ylim(0, 105)
    axis.set_ylabel("Accuracy (%)", fontsize=10)
    axis.set_title("Evaluation  -  Overall Accuracy: {:.2f}%  ({}/{} images)".format(
        accuracy, correct, total), fontsize=12, fontweight="bold")
    axis.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)

    figure.suptitle(timestamp(), fontsize=9, color="#6b7793", y=0.02)
    figure.tight_layout()
    figure.savefig(os.path.join(REPORTS_FOLDER, "web_evaluation_result.png"), dpi=130)
    plt.close(figure)


def save_training_log():
    """يحفظ سجل التدريب كاملاً بعد انتهائه."""
    text_path = os.path.join(REPORTS_FOLDER, "web_training_output.txt")
    with open(text_path, "w", encoding="utf-8") as file:
        file.write("Training Log - {}\n".format(timestamp()))
        file.write("=" * 55 + "\n\n")
        file.write("\n".join(training["log"]))
        file.write("\n")


# ------------------------- حالة التدريب -------------------------

training = {
    "running": False,     # هل التدريب يعمل الآن؟
    "log": [],            # أسطر المخرجات
    "finished": False,    # هل انتهى بنجاح؟
}

NOISE = ("oneDNN", "absl::", "cpu_feature_guard", "TF_ENABLE_ONEDNN",
         "To enable the following", "GPU support is not available",
         "WARNING: All log messages")


def clean_line(line):
    """يحذف ألوان الترمنال والمسافات الزائدة."""
    return re.sub(r"\x1b\[[0-9;]*m", "", line).rstrip()


def run_training(epochs):
    """يشغّل train.py في الخلفية ويجمع مخرجاته سطراً بسطر."""
    training["running"] = True
    training["finished"] = False
    training["log"] = ["Starting training for {} epochs ...".format(epochs), ""]

    # نمرّر عدد الجولات للسكربت عبر متغير بيئة
    environment = os.environ.copy()
    environment["EPOCHS"] = str(epochs)
    environment["PYTHONIOENCODING"] = "utf-8"

    process = subprocess.Popen(
        [sys.executable, "-u", "train.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=environment)

    for raw_line in process.stdout:
        line = clean_line(raw_line)

        if not line or any(word in line for word in NOISE):
            continue

        # أسطر شريط التقدم تتكرر كثيراً، نستبدل السطر السابق بدل تكديسها
        is_progress = re.match(r"^\s*\d+/\d+\s", line) is not None
        last_is_progress = (training["log"] and
                            re.match(r"^\s*\d+/\d+\s", training["log"][-1]) is not None)

        if is_progress and last_is_progress:
            training["log"][-1] = line
        else:
            training["log"].append(line)

        # نحتفظ بآخر 300 سطر فقط حتى لا تثقل الصفحة
        if len(training["log"]) > 300:
            del training["log"][0]

    process.wait()

    training["running"] = False
    training["finished"] = (process.returncode == 0)
    reset_model()          # حتى يُحمّل الموديل الجديد عند أول تنبؤ
    save_training_log()    # حفظ السجل تلقائياً في مجلد screenshots


# ------------------------- الصفحات -------------------------

@app.route("/")
def index():
    return render_template("index.html", info=model_info())


@app.route("/predict", methods=["POST"])
def predict_route():
    """يستقبل صورة من المستخدم ويعرض نتيجة التصنيف."""
    uploaded_file = request.files.get("image")

    if uploaded_file is None or uploaded_file.filename == "":
        return render_template("index.html", info=model_info(),
                               error="Please choose an image first.")

    if not uploaded_file.filename.lower().endswith(ALLOWED_EXTENSIONS):
        return render_template("index.html", info=model_info(),
                               error="Unsupported file type. Allowed: JPG, PNG, BMP, WEBP")

    if not os.path.exists(MODEL_PATH):
        return render_template("index.html", info=model_info(),
                               error="No trained model found. Go to the Training page first.")

    # حفظ الصورة باسم فيه الوقت حتى لا تتكرر الأسماء
    extension = os.path.splitext(uploaded_file.filename)[1].lower()
    saved_name = datetime.now().strftime("%Y%m%d_%H%M%S") + extension
    saved_path = os.path.join(UPLOAD_FOLDER, saved_name)
    uploaded_file.save(saved_path)

    results = predict_image(saved_path)

    # حفظ النتيجة تلقائياً في مجلد screenshots (نص + صورة PNG)
    save_prediction_report(saved_path, results, uploaded_file.filename)

    return render_template("index.html",
                           info=model_info(),
                           results=results,
                           best=results[0],
                           image_url="/" + saved_path.replace("\\", "/"),
                           image_name=uploaded_file.filename,
                           saved="screenshots/web_prediction_result.png")


@app.route("/train")
def train_page():
    curves = CURVES_IMAGE if os.path.exists(CURVES_IMAGE) else None
    return render_template("train.html", info=model_info(), curves=curves)


@app.route("/train/start", methods=["POST"])
def train_start():
    """يبدأ التدريب في خيط منفصل حتى لا تتجمّد الصفحة."""
    if training["running"]:
        return jsonify({"started": False, "message": "Training is already running."})

    epochs = int(request.json.get("epochs", 5))
    threading.Thread(target=run_training, args=(epochs,), daemon=True).start()

    return jsonify({"started": True})


@app.route("/train/status")
def train_status():
    """تسأله الصفحة كل ثانيتين لتحديث السجل."""
    return jsonify({
        "running": training["running"],
        "finished": training["finished"],
        "log": "\n".join(training["log"]),
    })


@app.route("/evaluate")
def evaluate_page():
    return render_template("evaluate.html", info=model_info())


@app.route("/evaluate/run", methods=["POST"])
def evaluate_run():
    """يقيّم الموديل على الصور الموجودة في test_images/<اسم الكلاس>/"""
    if not os.path.exists(MODEL_PATH):
        return jsonify({"error": "No trained model found."})

    _, class_names = get_model()

    rows = []
    total = 0
    correct = 0
    per_class = {name: [0, 0] for name in class_names}     # [صحيحة، الإجمالي]

    for class_name in sorted(os.listdir(TEST_FOLDER)):
        class_folder = os.path.join(TEST_FOLDER, class_name)

        if not os.path.isdir(class_folder) or class_name not in class_names:
            continue

        for file_name in sorted(os.listdir(class_folder)):
            if not file_name.lower().endswith(ALLOWED_EXTENSIONS):
                continue

            image_path = os.path.join(class_folder, file_name)
            predicted, confidence = predict_image(image_path)[0]

            is_correct = (predicted == class_name)
            total += 1
            per_class[class_name][1] += 1

            if is_correct:
                correct += 1
                per_class[class_name][0] += 1

            rows.append({
                "true": class_name,
                "file": file_name,
                "predicted": predicted,
                "confidence": confidence,
                "correct": is_correct,
                "image": "/" + image_path.replace("\\", "/"),
            })

    if total == 0:
        return jsonify({"error": "No images found in test_images/ organised into class folders."})

    summary = [{
        "name": name,
        "correct": values[0],
        "total": values[1],
        "accuracy": round(values[0] / values[1] * 100, 2) if values[1] else 0,
    } for name, values in per_class.items()]

    accuracy = round(correct / total * 100, 2)

    # حفظ التقرير تلقائياً في مجلد screenshots (نص + صورة PNG)
    save_evaluation_report(rows, summary, total, correct, accuracy)

    return jsonify({
        "rows": rows,
        "summary": summary,
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "saved": "screenshots/web_evaluation_result.png",
    })


# نجعل مجلدَي test_images و screenshots متاحين للعرض في المتصفح
@app.route("/test_images/<path:filename>")
def test_image_file(filename):
    return send_from_directory(TEST_FOLDER, filename)


@app.route("/screenshots/<path:filename>")
def report_file(filename):
    return send_from_directory(REPORTS_FOLDER, filename)


if __name__ == "__main__":
    print("=" * 55)
    print("تطبيق تصنيف الصور - افتحي المتصفح على العنوان:")
    print("    http://127.0.0.1:5000")
    print("لإيقاف التطبيق: اضغطي Ctrl + C")
    print("=" * 55)
    app.run(debug=False, port=5000)
