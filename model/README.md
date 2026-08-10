# مجلد الموديل

## الملفات الموجودة حالياً (ناتجة من تشغيل `train.py`)

| الملف | الوصف | الحجم |
|-------|--------|-------|
| `keras_model.h5` | الموديل المدرَّب على 5 كلاسات بدقة 88.28% | 9.4 ميجابايت |
| `labels.txt` | أسماء الكلاسات | أقل من 1 كيلوبايت |

**محتوى `labels.txt`:**

```
0 daisy
1 dandelion
2 roses
3 sunflowers
4 tulips
```

> صيغة كل سطر: `رقم الكلاس` ثم مسافة ثم `اسم الكلاس` — وهي نفس صيغة Teachable Machine بالضبط.

## لاستبدال الموديل بموديل من Teachable Machine

بعد الضغط على **Export Model → Tensorflow → Keras → Download my model** ينزل ملف `converted_keras.zip`. افتحيه وانسخي منه الملفين التاليين إلى هذا المجلد (مع استبدال الموجودين):

- `keras_model.h5`
- `labels.txt`

ثم شغّلي `python predict.py test_images/photo.jpg` — السكربت يعمل مع الموديلين بدون أي تعديل.
