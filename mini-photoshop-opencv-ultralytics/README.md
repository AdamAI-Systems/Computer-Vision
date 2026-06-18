# Mini Photoshop (Tkinter) + Image Segmentation (K-Means / YOLOv8-Seg)

## فكرة المشروع
هذا المشروع عبارة عن تطبيق سطح مكتب بسيط باسم **Mini Photoshop** مبني باستخدام **Tkinter** لعمل تعديلات أساسية على الصور، مع إضافة ميزة **Image Segmentation** بطريقتين:

- **Segmentation تقليدي** باستخدام K-Means.
- **Segmentation بالذكاء الاصطناعي** باستخدام **YOLOv8 Segmentation (Ultralytics)** مع أوزان جاهزة (`yolov8n-seg.pt`, `yolov8m-seg.pt`).

## الملفات
- `main.py`
  - نقطة التشغيل. ينشئ نافذة Tkinter ويربط `ImageEditor` مع `UI` و `ButtonHandler`.
- `ui.py`
  - بناء واجهة المستخدم (Canvas + Buttons + Brightness Slider).
- `button_handler.py`
  - ربط الأزرار بالأوامر (تحميل/حفظ/قص/طمس/تدوير/عكس/حواف/رمادي/تراجع/Segmentation).
- `image_editor.py`
  - منطق معالجة الصور (OpenCV/PIL) + K-Means Segmentation + YOLOv8 Segmentation.
- `configurations.py`
  - ملف موجود لكنه فارغ.
- `yolov8n-seg.pt`, `yolov8m-seg.pt`
  - أوزان YOLOv8 الخاصة بالـsegmentation. **لا يتم تضمينها في المستودع** ويتم تنزيلها تلقائياً بواسطة Ultralytics عند أول تشغيل.
- `runs/`
  - مجلد نواتج Ultralytics (يُنشأ تلقائياً عند التشغيل لحفظ نتائج التنبؤ مثل `runs/segment/predict/image0.jpg`).

## المزايا (Features)

### تعديلات أساسية على الصور
- **Load Image**: تحميل صورة (`jpg/png/jpeg`).
- **Save Image**: حفظ الصورة الحالية.
- **Crop**: اختيار منطقة على الـCanvas ثم قصها.
- **Blur**: Gaussian Blur.
- **Rotate 90°**: تدوير 90 درجة.
- **Flip Horizontal**: قلب أفقي.
- **Edge Detection**: Canny.
- **Grayscale**: تحويل لرمادي.
- **Undo**: التراجع (يعتمد على `history`).
- **Brightness Slider**: تعديل السطوع باستخدام `PIL.ImageEnhance`.

### Segmentation
- **Segmentation**
  - ينفذ `kmeans_segmentation()`.
- **segAI**
  - ينفذ `segment_yolo()` باستخدام `YOLO('yolov8n-seg.pt')` ثم يقرأ النتيجة من `runs/segment/predict/image0.jpg`.

## كيف يعمل YOLO Segmentation داخل التطبيق
في `ImageEditor.segment_yolo()`:
- يتم تشغيل `ultralytics.YOLO` على الصورة الأصلية.
- يتم حفظ الناتج تلقائيًا (save=True) في مجلد `runs/segment/predict/`.
- ثم يتم قراءة الصورة الناتجة وإظهارها داخل التطبيق.

## التشغيل

### المتطلبات
- Python 3.x
- حزم بايثون (تقريبًا):
  - `opencv-python`
  - `Pillow`
  - `numpy`
  - `ultralytics`

### تشغيل التطبيق
من داخل مجلد المشروع:
- `python main.py`

ثم:
1) اضغط **Load Image** لاختيار صورة.
2) طبّق أي تأثير.
3) جرّب:
   - **Segmentation** (K-Means)
   - **segAI** (YOLOv8 Seg)

## ملاحظات مهمة
- ميزة `segAI` تعتمد على إنشاء/تحديث مجلد `runs/segment/predict/` وقراءة `image0.jpg` منه.
- أوزان YOLO (`yolov8n-seg.pt` / `yolov8m-seg.pt`) يتم تنزيلها تلقائياً من Ultralytics عند أول استدعاء `YOLO('yolov8n-seg.pt')`، لذا تأكد من وجود اتصال بالإنترنت في أول تشغيل.

## اقتراح اسم مجلد أوضح
الاسم الحالي `part1` غير وصفي. أسماء مقترحة:
- `mini-photoshop-tkinter-yolov8-segmentation`
- `tkinter-image-editor-with-segmentation`
- `mini-photoshop-opencv-ultralytics`
