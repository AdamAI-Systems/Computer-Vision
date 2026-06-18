# Fire Detection using YOLOv8 (Ultralytics) – Train + Inference Notebooks

## فكرة المشروع
هذا المشروع يطبّق نموذج **YOLOv8** للكشف عن الحريق داخل الصور (Object Detection) باستخدام مكتبة **Ultralytics**.

يوجد Notebookين لتجهيز البيانات، التدريب، وتجربة الاستدلال. أحدهما يحتوي وظائف إضافية لإدارة الـcheckpoints والنسخ الاحتياطي على Google Drive.

## الملفات
- `Fire__Detection.ipynb`
  - Notebook (Google Colab) لتثبيت YOLOv8، تنزيل البيانات من KaggleHub، إعداد ملف YAML، التدريب، وتجربة كشف الحريق على صور.
  - يحتوي أيضًا وظائف لإدارة الاستئناف والنسخ الاحتياطي (backup/checkpoints).
- `Fire__Detection1.ipynb`
  - Notebook مشابه، لكنه “أبسط” من ناحية إدارة الاستئناف، ويركّز على التدريب المباشر.
- `Intelligent_Fire_Detection_Using_YOLOv8.pdf`
  - تقرير/شرح للمشروع.

## البيانات (Dataset)
يتم تنزيل البيانات تلقائيًا عبر KaggleHub:
- `ironwolf437/fire-detection-dataset`

ويتم نسخها داخل Colab إلى:
- `/content/fire-detection-dataset`

هيكلة البيانات على أسلوب YOLO:
- `train/images`, `train/labels`
- `valid/images`, `valid/labels`
- `test/images`, `test/labels`

ملاحظة: يوجد صور بصيغ مختلفة (`.jpg` وأحيانًا `.npy`) حسب محتويات الداتا.

## إعداد ملف `data.yaml`
الـNotebook يقوم بإنشاء ملف YAML (مثال):
- `path`: `/content/fire-detection-dataset`
- `train`: `train/images`
- `val`: `valid/images`
- `test`: `test/images`
- `nc`: `2`
- `names`: `['fire', 'no_fire']`

ويحفظه عادة باسم:
- `/content/fire_detection_data.yaml`

## التدريب (Training)
يتم تحميل وزن مبدئي (pretrained) ثم التدريب:
- `model = YOLO('yolov8n.pt')`

ثم:
- `model.train(data=yaml_path, epochs=50, batch=16, imgsz=640, device='cuda', ...)`

ويتم حفظ النتائج داخل مجلد runs (حسب إعدادات Ultralytics)، مثال:
- `/content/runs/detect/fire_detection/`
- الأوزان داخل:
  - `/content/runs/detect/fire_detection/weights/last.pt`
  - `/content/runs/detect/fire_detection/weights/best.pt`

## الاستئناف والنسخ الاحتياطي (موجود في Fire__Detection.ipynb)
الـNotebook يحتوي دوال تساعد على:
- الاستئناف من `last.pt` إذا انقطع التدريب.
- حفظ حالة التدريب في JSON.
- عمل backup كامل لمجلد التدريب إلى Google Drive.

## تجربة الاستدلال (Inference)
بعد التدريب، يمكن تحميل أفضل وزن (`best.pt`) وتشغيل الكشف على صورة:
- رفع صورة داخل Colab
- ثم `model.predict(...)` أو استخدام أدوات Ultralytics لعرض النتائج.

## التشغيل
### على Google Colab
1) افتح أحد الـNotebooks:
- `Fire__Detection.ipynb` (أنسب إذا تريد checkpoint/backup)
- `Fire__Detection1.ipynb` (أنسب للتجربة السريعة)
2) شغّل الخلايا بالترتيب.
3) تأكد من تفعيل GPU.

## اقتراح اسم مجلد أوضح
الاسم الحالي طويل وفيه أرقام. أسماء مقترحة:
- `fire-detection-yolov8`
- `yolov8-fire-smoke-detection`
- `fire-detection-ultralytics-yolov8`
