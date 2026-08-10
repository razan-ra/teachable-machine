"""
تدريب موديل تصنيف الصور على الجهاز مباشرة (بدون Teachable Machine وبدون Colab).

ماذا يفعل هذا السكربت؟
    1. يقرأ مجموعة البيانات الموجودة على الجهاز في مجلد dataset.
    2. ينظّف الصور التالفة.
    3. يجهّز الصور ويقسّمها إلى تدريب (80%) واختبار (20%).
    4. يبني الموديل بتقنية Transfer Learning (نفس تقنية Teachable Machine).
    5. يدرّب الموديل ويقيّمه.
    6. يحفظ الناتج في مجلد model بصيغة Teachable Machine:
         model/keras_model.h5
         model/labels.txt

طريقة التشغيل:
    python train.py
"""

import os
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")            # للحفظ في ملف صورة بدون فتح نافذة
import matplotlib.pyplot as plt
from PIL import Image

# ------------------------- الإعدادات -------------------------

# مجموعة البيانات موجودة مسبقاً في مجلد dataset على الجهاز.
# الرابط أدناه للمرجع فقط (مصدر البيانات الأصلي)، ولا يُستخدم للتنزيل.
DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
DATASET_NAME = "flower_photos"

DATASET_DIR = "dataset"                       # مجلد البيانات
MODEL_DIR = "model"                           # مجلد حفظ الموديل
CURVES_PATH = "screenshots/training_curves.png"

IMAGE_SIZE = (224, 224)    # الحجم الذي تتوقعه شبكة MobileNetV2
BATCH_SIZE = 32            # عدد الصور في الدفعة الواحدة
# عدد جولات التدريب (5 كافية على المعالج CPU)
# يمكن تغييره من تطبيق الويب عبر متغير البيئة EPOCHS
EPOCHS = int(os.environ.get("EPOCHS", 5))
VALIDATION_SPLIT = 0.2     # 20% من الصور للاختبار و 80% للتدريب
SEED = 123                 # رقم ثابت ليكون التقسيم نفسه في كل مرة


# ------------------------- 1) قراءة البيانات -------------------------

def load_dataset():
    """
    يقرأ مجموعة البيانات الموجودة على الجهاز في مجلد dataset ويرجع مسارها.

    البيانات موجودة مسبقاً، لذلك لا يوجد أي تنزيل هنا.
    إذا لم يجد المجلد فسيطبع رسالة توضّح كيف يتم إحضاره.
    """
    print("\n[1/6] Loading local dataset ...")

    data_dir = os.path.join(DATASET_DIR, DATASET_NAME)

    if not os.path.isdir(data_dir):
        print("   ERROR: dataset folder not found: {}".format(data_dir))
        print("   Expected structure: {}/<class name>/<images>".format(data_dir))
        print("   Source (download manually if needed): {}".format(DATASET_URL))
        raise SystemExit(1)

    print("   Dataset path :", data_dir)
    print("   Classes found:")

    total = 0
    for class_name in sorted(os.listdir(data_dir)):
        class_path = os.path.join(data_dir, class_name)
        if os.path.isdir(class_path):
            count = len(os.listdir(class_path))
            total += count
            print("      - {:<15} {} images".format(class_name, count))

    print("   Total images :", total)

    return data_dir


# ------------------------- 2) تنظيف الصور التالفة -------------------------

def clean_images(folder_path):
    """تحذف أي ملف لا يمكن فتحه كصورة، لأنه يوقف التدريب برسالة خطأ."""
    removed = 0

    for class_name in sorted(os.listdir(folder_path)):
        class_path = os.path.join(folder_path, class_name)
        if not os.path.isdir(class_path):
            continue

        for file_name in os.listdir(class_path):
            file_path = os.path.join(class_path, file_name)
            try:
                with Image.open(file_path) as image:
                    image.verify()      # فحص سلامة الملف
            except Exception:
                os.remove(file_path)
                removed += 1

    return removed


# ------------------------- 3) تجهيز البيانات -------------------------

def normalize(image, label):
    """تحويل قيم البكسل من المدى 0..255 إلى المدى -1..1 (نفس معادلة predict.py)."""
    return (image / 127.5) - 1, label


def prepare_datasets(data_dir):
    """
    يقرأ الصور من المجلدات ويقسّمها إلى:
      - 80% للتدريب  (subset='training')
      - 20% للاختبار (subset='validation')
    """
    print("\n[3/6] Loading and preparing images ...")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE)

    # ملاحظة مهمة: يجب ترك الخلط مفعّلاً (shuffle الافتراضي) مع نفس الـ seed،
    # لأن Keras يخلط قائمة الملفات قبل التقسيم. بدون الخلط تكون صور الاختبار
    # كلها من آخر كلاس فقط، فيصبح التقييم غير صحيح.
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE)

    class_names = train_ds.class_names
    print("   Class names:", class_names)

    train_ds = train_ds.map(normalize).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(normalize).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, class_names


# ------------------------- 4) بناء الموديل -------------------------

def build_model(number_of_classes):
    """
    بناء الموديل بتقنية Transfer Learning:
    نأخذ شبكة MobileNetV2 المدرَّبة مسبقاً على ملايين الصور (مجمّدة)،
    ونضيف فوقها طبقة صغيرة نُدرّبها على كلاساتنا فقط.
    """
    print("\n[4/6] Building the model ...")

    # زيادة تنوّع الصور أثناء التدريب لتقليل الحفظ عن ظهر قلب (Overfitting)
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ], name="data_augmentation")

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMAGE_SIZE + (3,), include_top=False, weights="imagenet")
    base_model.trainable = False        # تجميد الشبكة: نستفيد من خبرتها بدون إعادة تدريبها

    inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,))
    x = data_augmentation(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(number_of_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"])

    return model


# ------------------------- 5) التقييم -------------------------

def evaluate_model(model, val_ds, class_names):
    """يحسب الدقة النهائية وجدول الالتباس (Confusion Matrix)."""
    print("\n[6/6] Evaluating the model ...")

    loss, accuracy = model.evaluate(val_ds, verbose=0)
    print("   Loss     : {:.4f}".format(loss))
    print("   Accuracy : {:.2f}%".format(accuracy * 100))

    # نمرّ على صور الاختبار مرة واحدة فقط، ونجمع الإجابة الحقيقية والمتوقّعة معاً
    # (المرور مرتين قد يعطي ترتيباً مختلفاً للصور فتختلط النتائج)
    y_true = []
    y_pred = []
    for images, labels in val_ds:
        probabilities = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probabilities, axis=1).tolist())

    n = len(class_names)
    confusion = np.zeros((n, n), dtype=int)
    for true_index, pred_index in zip(y_true, y_pred):
        confusion[true_index][pred_index] += 1

    print("\n   Confusion Matrix (rows = true class, columns = predicted):")
    print("   {:<14}".format(""), "".join("{:<14}".format(name) for name in class_names))
    for i, name in enumerate(class_names):
        print("   {:<14}".format(name), "".join("{:<14}".format(v) for v in confusion[i]))

    print("\n   Accuracy per class:")
    for i, name in enumerate(class_names):
        total = confusion[i].sum()
        print("     - {:<15} {}/{}  ({:.2f}%)".format(
            name, confusion[i][i], total, confusion[i][i] / total * 100))


def save_curves(history):
    """يرسم منحنيات الدقة والخطأ ويحفظها كصورة للتقرير."""
    os.makedirs(os.path.dirname(CURVES_PATH), exist_ok=True)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(CURVES_PATH, dpi=120)
    print("   Training curves saved to:", CURVES_PATH)


# ------------------------- 6) الحفظ -------------------------

def save_model(model, class_names):
    """يحفظ الموديل وأسماء الكلاسات بنفس صيغة Teachable Machine."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, "keras_model.h5")
    model.save(model_path)
    print("   Model saved to:", model_path)

    labels_path = os.path.join(MODEL_DIR, "labels.txt")
    with open(labels_path, "w", encoding="utf-8") as file:
        for index, name in enumerate(class_names):
            file.write("{} {}\n".format(index, name))
    print("   Labels saved to:", labels_path)


# ------------------------- البرنامج الرئيسي -------------------------

def main():
    print("=" * 55)
    print("Image Classification - Model Training")
    print("TensorFlow version:", tf.__version__)
    if tf.config.list_physical_devices("GPU"):
        print("Device: GPU")
    else:
        print("Device: CPU (slower than GPU but works fine)")
    print("=" * 55)

    # 1) البيانات
    data_dir = load_dataset()

    # 2) التنظيف
    print("\n[2/6] Removing corrupted images ...")
    removed = clean_images(data_dir)
    print("   Corrupted images removed:", removed)

    # 3) التجهيز
    train_ds, val_ds, class_names = prepare_datasets(data_dir)

    # 4) البناء
    model = build_model(len(class_names))

    # 5) التدريب
    print("\n[5/6] Training for {} epochs ...".format(EPOCHS))
    print("   This may take several minutes, please wait.\n")
    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

    save_curves(history)

    # 6) التقييم والحفظ
    evaluate_model(model, val_ds, class_names)

    print("\nSaving files ...")
    save_model(model, class_names)

    print("\n" + "=" * 55)
    print("Training completed successfully.")
    print("Try it with:  python predict.py test_images/photo.jpg")
    print("=" * 55)


if __name__ == "__main__":
    main()
