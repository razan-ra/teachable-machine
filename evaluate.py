"""
تقييم الموديل على مجموعة صور اختبار.

طريقة الترتيب المطلوبة للمجلدات (اسم المجلد = اسم الكلاس):

    test_images/
        Cat/
            1.jpg
            2.jpg
        Dog/
            1.jpg
            2.jpg

طريقة التشغيل:
    python evaluate.py
"""

import os
import numpy as np

# نستفيد من نفس الدوال الموجودة في ملف predict.py بدل إعادة كتابتها
from predict import load_my_model, load_labels, prepare_image

TEST_FOLDER = "test_images"
IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    print("Loading model ...")
    model = load_my_model()
    labels = load_labels()

    total = 0        # عدد كل الصور
    correct = 0      # عدد الصور التي صنّفها الموديل بشكل صحيح

    # عدّاد لكل كلاس: [عدد الصور الصحيحة، عدد صور الكلاس]
    per_class = {label: [0, 0] for label in labels}

    for class_name in sorted(os.listdir(TEST_FOLDER)):
        class_folder = os.path.join(TEST_FOLDER, class_name)

        # نتجاهل الملفات ونأخذ المجلدات فقط
        if not os.path.isdir(class_folder):
            continue

        if class_name not in labels:
            print("Note: folder '{}' does not match any class in labels.txt - skipped.".format(class_name))
            continue

        print("\nClass:", class_name)

        for file_name in sorted(os.listdir(class_folder)):
            if not file_name.lower().endswith(IMAGE_TYPES):
                continue

            image_path = os.path.join(class_folder, file_name)

            data = prepare_image(image_path)
            predictions = model.predict(data, verbose=0)[0]
            predicted_label = labels[int(np.argmax(predictions))]
            confidence = float(np.max(predictions)) * 100

            total += 1
            per_class[class_name][1] += 1

            if predicted_label == class_name:
                correct += 1
                per_class[class_name][0] += 1
                mark = "correct"
            else:
                mark = "WRONG"

            print("  {:<20} -> {:<15} ({:.2f}%)  {}".format(
                file_name, predicted_label, confidence, mark))

    # طباعة النتيجة النهائية
    print("\n=========================================")
    if total == 0:
        print("No images found in", TEST_FOLDER)
        return

    print("Total images   :", total)
    print("Correct        :", correct)
    print("Accuracy       : {:.2f}%".format(correct / total * 100))
    print("=========================================")

    print("\nAccuracy per class:")
    for label, (right, count) in per_class.items():
        if count == 0:
            print("  - {:<20} no images".format(label))
        else:
            print("  - {:<20} {}/{}  ({:.2f}%)".format(label, right, count, right / count * 100))


if __name__ == "__main__":
    main()
