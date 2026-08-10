# مجلد المخرجات (Screenshots)

## أ) مخرجات تُحفظ تلقائياً من تطبيق الويب

عند استخدام `app.py` تُحفظ نتيجة كل عملية هنا تلقائياً — **بدون الحاجة لالتقاط صور شاشة**:

| الملف | المحتوى | ينتج من |
|-------|---------|---------|
| `web_prediction_result.png` | صورة تحتوي الصورة المدخلة + رسم نسب كل الكلاسات | صفحة Predict |
| `web_predictions_log.txt` | سجل بكل عمليات التنبؤ مع الوقت | صفحة Predict |
| `web_evaluation_result.png` | رسم بياني لدقة كل كلاس مع الدقة الكلية | صفحة Evaluation |
| `web_evaluation_output.txt` | تقرير التقييم التفصيلي لكل صورة | صفحة Evaluation |
| `web_training_output.txt` | سجل التدريب كاملاً | صفحة Training |

## ب) مخرجات تشغيل الترمنال

| الملف | المحتوى |
|-------|---------|
| `training_output.txt` | سجل `python train.py` مع Confusion Matrix ودقة كل كلاس |
| `training_curves.png` | منحنيات الدقة (Accuracy) والخطأ (Loss) عبر الجولات |
| `predict_output.txt` | مخرجات `python predict.py` |
| `evaluate_output.txt` | مخرجات `python evaluate.py` |

## ج) صور الشاشة اليدوية (اختيارية)

المهمة تطلب صورة للمخرجات، والملفات أعلاه تفي بذلك. لإضافة صور شاشة حقيقية أيضاً:

| اسم الملف المقترح | ماذا يصوّر |
|---|---|
| `1_web_predict.png` | صفحة Predict في المتصفح مع نتيجة التصنيف |
| `2_web_training.png` | صفحة Training أثناء التدريب مع السجل المباشر |
| `3_web_evaluation.png` | صفحة Evaluation مع جدول النتائج والدقة |
| `4_terminal.png` | مخرجات الترمنال عند تشغيل السكربتات |

**طريقة أخذ صورة للشاشة في ويندوز:** `Win + Shift + S` ← حدّدي المنطقة ← الصقيها في تطبيق Paint واحفظيها هنا.
