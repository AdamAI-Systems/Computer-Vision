# Face Direction Classification (Front/Left/Right/Up/Down) – CNN (TensorFlow/Keras)

## فكرة المشروع
هذا المشروع يهدف إلى **تحديد اتجاه الوجه** في الصورة (Face Direction / Head Orientation) ضمن 5 فئات:

- `Front`
- `Left`
- `Right`
- `Up`
- `Down`

التطبيق مبني كنموذج **تصنيف صور (Image Classification)** باستخدام **CNN** عبر TensorFlow/Keras.

## الملفات
- `Face_Direction_Project (1).ipynb`
  - Notebook (Google Colab) يحتوي تجهيز هيكلة المشروع، تقسيم البيانات، التدريب، التقييم، حفظ النموذج، وتجارب تفاعلية (رفع صورة/كاميرا).
- `تعليم الآله فهم الانتباه البشري .pdf`
  - تقرير/عرض للمشروع.

## هيكلة البيانات المتوقعة
الـNotebook يفترض وجود بيانات مصنفة بمجلدات حسب الاتجاه.

يوجد كود يحاول القراءة من مسار مثل:
- `/content/drive/MyDrive/Face_Direction_Project/...`

والفئات تكون داخل مجلد مصدر (حسب إعداد `src_path`) مثل:
- `Face_Direction_Data/Front`
- `Face_Direction_Data/Left`
- `Face_Direction_Data/Right`
- `Face_Direction_Data/Up`
- `Face_Direction_Data/Down`

ثم يتم تقسيمها إلى:
- `train/<class>` بنسبة 70%
- `val/<class>` بنسبة 15%
- `test/<class>` بنسبة 15%

## أهم مكونات الكود

### 1) إعداد المجلدات داخل Google Drive
ينشئ مجلدات مثل:
- `data/train`, `data/val`, `data/test`
- `results`, `model`, `demo`

### 2) تجهيز البيانات (Dataset Class)
Class: `FaceDirectionDataset`
- يقوم باختيار عينة لكل فئة (`sample_per_class`)
- ينقل الصور إلى train/val/test عبر `shutil.move`
- يبني `ImageDataGenerator` للتدريب مع Augmentation

### 3) بناء النموذج (Model Class)
Class: `FaceDirectionModel`
- CNN متدرّج (Conv2D + MaxPool) ثم Flatten ثم Dense + Dropout
- loss: `categorical_crossentropy`
- metric: `accuracy`

### 4) التدريب والتقييم
- تدريب عبر `model.fit(train_gen, validation_data=val_gen, epochs=...)`
- تقييم على test set عبر `model.evaluate(test_gen)`
- رسم منحنيات accuracy/loss

### 5) حفظ النموذج
- يتم حفظ النموذج بصيغة H5 داخل Drive، مثال:
  - `/content/drive/MyDrive/Face_Direction_Project/Face_Direction_Model.h5`

### 6) التجربة التفاعلية (رفع صورة / كاميرا)
يوجد كلاس للتجربة:
- `FaceDirectionInteractive`: رفع صورة داخل Colab (`files.upload`) ثم التنبؤ.
- `FaceDirectionLive`: محاولة تشغيل كاميرا (قد لا تعمل داخل Colab).
- يوجد أيضًا كود لتفعيل كاميرا المتصفح عبر `take_photo()` (JavaScript) ثم التنبؤ.

## التشغيل (Google Colab)
1) افتح `Face_Direction_Project (1).ipynb` على Colab.
2) شغّل mount للـDrive.
3) تأكد أن مجلد بيانات الصور موجود فعليًا في المسار الذي يشير إليه `src_path`.
4) شغّل تجهيز generators ثم التدريب.
5) شغّل خلايا الاختبار (رفع صورة) للتحقق من التنبؤ.

## ملاحظات مهمة
- الكود يعتمد على Google Drive ومسارات `/content/drive/...`.
- `prepare_dataset()` يستخدم `shutil.move` (أي ينقل الصور من مكانها الأصلي). إذا تريد الاحتفاظ بالنسخة الأصلية، يلزم تغييره إلى `shutil.copy`.

## اقتراح اسم مجلد أوضح
الاسم الحالي يحتوي أسماء أعضاء فقط. أسماء مقترحة:
- `face-direction-classification-cnn`
- `head-direction-classifier-5classes`
- `face-orientation-classification`
