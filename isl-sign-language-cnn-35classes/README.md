# Indian Sign Language Recognition (ISL) – CNN Classifier (35 Classes)

## فكرة المشروع
هذا المشروع يبني نموذج **CNN** للتعرف على **لغة الإشارة الهندية (Indian Sign Language)** وتصنيف الإشارة إلى 35 فئة:

- الأرقام: 1 إلى 9
- الحروف: A إلى Z

المشروع يعتمد على TensorFlow/Keras، ويستخدم معالجة صور بسيطة (تحسين الحواف) وـData Augmentation لتحسين التعميم.

## الملفات
- `ISL_Recognitionccc.ipynb`
  - Notebook (مُعد غالبًا لـ Google Colab) يحتوي كامل خطوات تحميل البيانات، التحضير، التدريب، والتقييم.
- `CNN_Indian_Sign_Language_Recognition.pdf`
  - تقرير/عرض للمشروع.

## كيف يعمل الكود (ملخص)

### 1) المتطلبات والتهيئة
- يستخدم TensorFlow/Keras + OpenCV + scikit-learn.
- يوجد خلية لضبط GPU، وتشغل `InteractiveSession`.

### 2) تحميل البيانات (Kaggle)
الـNotebook ينزّل Dataset من Kaggle:
- `prathumarikeri/indian-sign-language-isl`

ويطلب رفع ملف `kaggle.json` داخل Colab ثم ينفّذ:
- `kaggle datasets download ...`
- `unzip ... -d isl_dataset`

### 3) تجهيز البيانات
- مسار البيانات داخل الـNotebook:
  - `DATA_PATH = '/content/isl_dataset/Indian'`
- حجم الصور:
  - `IMG_SIZE = 64`
- عدد الفئات:
  - `NUM_CLASSES = 35`

#### معالجة الصور
- يقرأ الصور grayscale.
- يطبّق `apply_edge_enhancement` (Gaussian blur + adaptive threshold + Otsu) لتحسين الحواف.
- يغيّر حجم الصور إلى `64x64`.
- يطبّع القيم إلى `[0..1]`.
- يعمل `to_categorical` للييبلز.

#### تقسيم البيانات
- يستخدم `train_test_split(..., stratify=labels)` بنسبة اختبار 20%.

### 4) Data Augmentation
يستخدم `ImageDataGenerator` مع:
- rotation / shift / zoom / shear

### 5) بناء نموذج CNN
نموذج `Sequential` يتكون من 4 كتل Conv + BN + ReLU + Pooling/Dropout ثم Fully-Connected:
- إخراج نهائي `Dense(35, softmax)`.

### 6) التدريب والحفظ
- `categorical_crossentropy` + `accuracy`.
- Callbacks:
  - EarlyStopping
  - ReduceLROnPlateau
  - ModelCheckpoint إلى `best_model.keras`
  - Callback مخصص `StopAtAccuracy` لإيقاف التدريب عند وصول الدقة 100%.

### 7) التقييم
يستخدم أدوات مثل:
- `classification_report`
- `confusion_matrix`
- `cohen_kappa_score`

## التشغيل (Google Colab)
1) افتح `ISL_Recognitionccc.ipynb` في Colab.
2) شغّل الخلايا بالترتيب.
3) عند خطوة Kaggle:
- ارفع ملف `kaggle.json`.
4) انتظر تحميل البيانات وفك الضغط.
5) شغّل التدريب.

## ملاحظات مهمة
- المشروع مرتبط بـColab (مسارات `/content/...` + رفع `kaggle.json`).
- تشغيل GPU session أكثر من مرة قد يسبب تحذير/مشكلة؛ الأفضل تشغيل خلية GPU مرة واحدة فقط.

## اقتراح اسم مجلد أوضح
الاسم الحالي `bb` غير وصفي. أسماء مقترحة:
- `isl-sign-language-cnn-35classes`
- `indian-sign-language-recognition-cnn`
- `hand-sign-classification-isl`
