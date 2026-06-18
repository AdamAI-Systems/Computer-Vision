# FaceAgeGender_AI – Age & Gender Prediction from Face Images (UTKFace)

## فكرة المشروع
هذا المشروع يبني نموذج **تعلم عميق متعدد المهام (Multi-Task Learning)** يتنبأ من صورة الوجه بـ:

- **الجنس** (Binary classification: 0/1)
- **العمر** (Regression)

ويستخدم Dataset من نوع **UTKFace** حيث يتم استخراج العمر والجنس من اسم الملف بصيغة مثل:

`age_gender_race_date.jpg`

## الملفات
- `code/Untitled48_(1) (1).ipynb`
  - Notebook مُعد للتشغيل على Google Colab.
  - يحتوي تجهيز البيانات، بناء نموذج CNN، التدريب، التقييم، ورسم النتائج.
- `FaceAgeGender_AI.pdf`
  - تقرير/مستند مرفق.

## كيف يعمل الكود (ملخص)
1) **تثبيت واستيراد المكتبات**
- TensorFlow / NumPy / scikit-learn / OpenCV.

2) **جلب البيانات من Google Drive**
- يقوم بربط Drive باستخدام:
  - `drive.mount('/content/drive')`
- يفك ملف مضغوط (مثال):
  - `/content/drive/MyDrive/part3.tar.gz`
  إلى مسار:
  - `/content/drive/MyDrive/UTKFace/`
- ثم ينقل صور `part3/` إلى مجلد موحد:
  - `/content/drive/MyDrive/UTKFace/images/`

3) **قراءة الصور واستخراج Labels**
- يتم قراءة كل صورة، تصغيرها إلى `64x64`، وتطبيع القيم إلى `[0..1]`.
- يتم استخراج:
  - `age` من الجزء الأول من الاسم
  - `gender` من الجزء الثاني من الاسم
- يتم عمل فلترة لقيم غير منطقية (العمر خارج 0..116).

4) **تقسيم البيانات**
- التقسيم النهائي المقصود:
  - 70% تدريب
  - 15% تحقق
  - 15% اختبار
- مع `stratify=genders` للحفاظ على توازن الجنس قدر الإمكان.

5) **Data Augmentation**
Augmentation معتدل حتى لا يخرب ملامح الوجه:
- `random_flip_left_right`
- `random_brightness` بسيط
- `random_contrast` بسيط

6) **النموذج (CNN Multi-Output)**
- شبكة CNN متدرجة مع BatchNorm وDropout.
- استخدام `GlobalAveragePooling2D` بدل `Flatten`.
- مخرجات النموذج:
  - `gender_output`: Sigmoid
  - `age_output`: Linear

7) **Loss / Metrics**
- للجنس: `BinaryFocalLoss` (مخصص داخل المشروع)
- للعمر: `Huber loss`
- Metrics:
  - للجنس: Accuracy + Precision + Recall
  - للعمر: MAE + MSE
- Loss weights:
  - `gender_output`: 1.5
  - `age_output`: 1.0

8) **التدريب والحفظ**
- يستخدم Callbacks:
  - EarlyStopping على `val_loss`
  - ReduceLROnPlateau
  - ModelCheckpoint يحفظ أفضل نموذج باسم: `best_face_model.h5`

9) **التحليل**
- رسم منحنيات التدريب/التحقق.
- دالة `analyze_predictions(...)` لعرض عينات وتفاصيل الأخطاء.

## التشغيل (Google Colab)
1) افتح `code/Untitled48_(1) (1).ipynb` في Colab.
2) شغّل الخلايا بالترتيب.
3) عدّل المسارات حسب مكان البيانات عندك في Drive، خصوصًا:
- `compressed_file = '/content/drive/MyDrive/part3.tar.gz'`
- `extract_path = '/content/drive/MyDrive/UTKFace/'`
- `data_path = "/content/drive/MyDrive/UTKFace/images/"`

## ملاحظات مهمة
- المشروع حاليًا **مربوط بـ Colab/Google Drive** (مسارات `/content/...`).
- لا يوجد ملف اعتماديات (`requirements.txt`). إذا تبغى تشغيل محليًا، نحتاج نضيف واحد.
- Dataset UTKFace كبير؛ التدريب على CPU سيكون بطيئًا جدًا.

## اقتراح اسم مجلد أوضح
الاسم الحالي `FaceAgeGender_AI` جيد، لكن إذا تبغى اسم أدق:
- `utkface-age-gender-multitask-cnn`
- `face-age-gender-estimation-tensorflow`
- `age-gender-prediction-utkface`
