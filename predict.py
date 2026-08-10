"""
تصنيف صورة باستخدام موديل مدرَّب على Teachable Machine.

طريقة التشغيل:
    python predict.py test_images/photo.jpg
"""

import sys
import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

# مسارات ملفات الموديل (كما نزّلناها من Teachable Machine)
MODEL_PATH = "model/keras_model.h5"
LABELS_PATH = "model/labels.txt"

# الموديل يتوقع صورة بحجم 224x224 بكسل
IMAGE_SIZE = (224, 224)


def fix_keras3_compatibility():
    """
    موديل Teachable Machine قديم قليلاً، وإصدارات Keras الحديثة (3.x)
    ترفض تحميله بسبب خاصية اسمها groups. هذه الدالة تتجاهل تلك الخاصية.
    """
    from tensorflow.keras.layers import DepthwiseConv2D

    class FixedDepthwiseConv2D(DepthwiseConv2D):
        def __init__(self, *args, **kwargs):
            kwargs.pop("groups", None)
            super().__init__(*args, **kwargs)

    return {"DepthwiseConv2D": FixedDepthwiseConv2D}


def load_my_model():
    """تحميل الموديل من ملف keras_model.h5"""
    try:
        return load_model(MODEL_PATH, compile=False)
    except (TypeError, ValueError):
        # محاولة ثانية في حال كان إصدار Keras حديثاً
        return load_model(MODEL_PATH, compile=False,
                          custom_objects=fix_keras3_compatibility())


def load_labels():
    """
    قراءة أسماء الكلاسات من ملف labels.txt
    شكل الملف: كل سطر فيه رقم ثم اسم الكلاس، مثل:  0 Cat
    """
    labels = []
    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                # نحذف الرقم في بداية السطر ونبقي الاسم فقط
                labels.append(line.split(" ", 1)[1])
    return labels


def prepare_image(image_path):
    """تجهيز الصورة بنفس الطريقة التي دُرِّب عليها الموديل"""
    image = Image.open(image_path).convert("RGB")          # تحويل الصورة إلى ألوان RGB
    image = ImageOps.fit(image, IMAGE_SIZE, Image.LANCZOS)  # قص وتصغير إلى 224x224
    image_array = np.asarray(image, dtype=np.float32)       # تحويل الصورة إلى أرقام
    image_array = (image_array / 127.5) - 1                 # جعل القيم بين -1 و 1
    return np.expand_dims(image_array, axis=0)              # الشكل المطلوب: (1, 224, 224, 3)


def main():
    # التأكد من أن المستخدم كتب مسار الصورة
    if len(sys.argv) < 2:
        print("Please provide the image path, for example:")
        print("    python predict.py test_images/photo.jpg")
        return

    image_path = sys.argv[1]

    print("Loading model ...")
    model = load_my_model()
    labels = load_labels()

    # التنبؤ بالصورة
    data = prepare_image(image_path)
    predictions = model.predict(data, verbose=0)[0]

    # الكلاس صاحب أعلى نسبة هو النتيجة
    best_index = int(np.argmax(predictions))
    best_label = labels[best_index]
    confidence = float(predictions[best_index]) * 100

    print("\n=========================================")
    print("Image      :", image_path)
    print("Prediction :", best_label)
    print("Confidence : {:.2f}%".format(confidence))
    print("=========================================")

    # عرض نسبة كل كلاس
    print("\nAll class probabilities:")
    for label, score in zip(labels, predictions):
        print("  - {:<20} {:.2f}%".format(label, float(score) * 100))


if __name__ == "__main__":
    main()
