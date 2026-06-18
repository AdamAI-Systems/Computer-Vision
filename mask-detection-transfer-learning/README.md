# Face Mask Detection (With Mask / Without Mask) – MobileNetV2 Transfer Learning (TensorFlow)

## فكرة المشروع
هذا المشروع يطبّق **كشف ارتداء الكمامة** من صور الوجه (تصنيف ثنائي):

- `with_mask`
- `without_mask`

التنفيذ داخل Notebook على Google Colab ويستخدم **Transfer Learning** عبر **MobileNetV2 (ImageNet pretrained)** مع Fine‑Tuning لعدد من الطبقات الأخيرة.

## الملفات
- `project_cnn (4).ipynb`
  - Notebook (Google Colab) يحتوي إعداد Kaggle، تنزيل الداتا، تجهيزها، تدريب نموذج MobileNetV2، حفظ checkpoints على Google Drive، وتسجيل التدريب على Weights & Biases.
- `كشف_الكمامة_باستخدام_الشبكات_العصبية.pdf`
  - تقرير/عرض يشرح المشروع.

## Dataset
يتم تنزيل البيانات من Kaggle:
- `omkargurav/face-mask-dataset`

وبعد فك الضغط تصبح البيانات ضمن:
- `face_mask_data/data/with_mask`
- `face_mask_data/data/without_mask`

عدد الصور (كما يظهر في مخرجات الـNotebook):
- مع كمامة: `3725`
- بدون كمامة: `3828`

## تقسيم البيانات (Train/Val/Test)
الـNotebook يقوم بتقسيم الصور إلى:
- Train: 70%
- Validation: 15%
- Test: 15%

ويكتبها في:
- `/content/dataset/train/<class>`
- `/content/dataset/val/<class>`
- `/content/dataset/test/<class>`

## تجهيز البيانات + Augmentation
يستخدم `ImageDataGenerator` مع Augmentation متقدم للتدريب، بما في ذلك:
- `rotation_range`, `shift`, `zoom`, `shear`
- `brightness_range` (مهم للصور ذات الإضاءة الضعيفة)
- `channel_shift_range` (لدعم الكمامات الداكنة)
- `horizontal_flip`

بينما validation/test بدون Augmentation (فقط `rescale=1./255`).

## النموذج (Model)
- Backbone: `tf.keras.applications.MobileNetV2(include_top=False, weights='imagenet')`
- Fine‑Tuning: تجميد أغلب الطبقات وتفعيل التدريب لآخر ~30 طبقة.
- Head:
  - `GlobalAveragePooling2D`
  - `BatchNormalization`
  - `Dense(256, relu, L2 regularization)`
  - `Dropout(0.5)`
  - `Dense(1, sigmoid)`

Loss/Optimizer:
- `binary_crossentropy`
- `Adam(lr=1e-4)`

## التدريب + الحفظ على Google Drive
يحفظ التدريب داخل Drive بمسار مثل:
- `/content/drive/MyDrive/Mask_Model_Save/`

ويستخدم Callbacks:
- `EarlyStopping`
- `ModelCheckpoint` لأفضل نموذج (`best_mask_model.h5`)
- `ModelCheckpoint` لآخر weights لاستكمال التدريب (`last_checkpoint.weights.h5`)
- `ReduceLROnPlateau`

ويحفظ أيضًا رسم منحنيات التدريب كصورة (`training_plot.png`).

## تتبع التدريب باستخدام W&B
يوجد دمج مع Weights & Biases:
- `wandb.login()`
- `wandb.init(project='face_mask_detection', ...)`
- `WandbMetricsLogger` داخل callbacks

## التشغيل (Google Colab)
1) افتح `project_cnn (4).ipynb` على Colab.
2) فعّل GPU (الخلايا تبدأ بـ `!nvidia-smi`).
3) نزّل الداتا من Kaggle.
4) شغّل تجهيز الـDataLoaders.
5) شغّل تدريب MobileNetV2.

## ملاحظة أمنية مهمة جدًا
الـNotebook يحتوي `KAGGLE_USERNAME` و `KAGGLE_KEY` (توكن Kaggle) مكتوبة داخل الكود (Hardcoded).
- **لا يجب نشر هذا التوكن أو رفعه على GitHub.**
- الأفضل استخدام طريقة آمنة مثل:
  - رفع `kaggle.json` يدويًا داخل Colab.
  - أو تخزينه في Secrets/Environment variables بدون تضمين القيمة داخل الملف.

## اقتراح اسم مجلد أوضح
الاسم الحالي مختصر. أسماء مقترحة:
- `face-mask-detection-mobilenetv2`
- `mask-detection-transfer-learning`
- `face-mask-classification-tensorflow`
