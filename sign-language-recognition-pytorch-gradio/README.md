# American Sign Language (ASL) Alphabet Recognition – ResNet18 (PyTorch) + Gradio

## فكرة المشروع
هذا المشروع يبني نموذج **تصنيف صور** للتعرف على إشارات **لغة الإشارة الأمريكية (ASL Alphabet)**.

الـNotebook يقوم بـ:
- تنزيل Dataset جاهز من Kaggle (ASL Alphabet).
- تدريب نموذج **ResNet18 pretrained** (Transfer Learning) باستخدام PyTorch.
- تقييم النتائج عبر **Confusion Matrix** و `classification_report`.
- تشغيل واجهة **Gradio** للتجربة عبر رفع صورة أو كاميرا.

## الملفات
- `Sign_Language_Recognition_.ipynb`
  - Notebook (Google Colab) يحتوي كامل خطوات التحضير، التدريب، التقييم، وتشغيل واجهة Gradio.
- `Neural Networks.pdf`
  - تقرير/عرض للمشروع.

## Dataset
البيانات يتم تنزيلها عبر Kaggle CLI:
- `grassknoted/asl-alphabet`

ويتم فك الضغط إلى مجلد مثل:
- `./asl_data/asl_alphabet_train/asl_alphabet_train`

عدد الفئات في الكود: `29` فئة:
- الحروف `A-Z` (26)
- بالإضافة إلى: `del`, `nothing`, `space`

## الاعتماديات (Libraries)
- PyTorch / torchvision
- scikit-learn (للتقييم)
- seaborn / matplotlib (للرسوم)
- gradio (للواجهة)
- Kaggle CLI (لتنزيل البيانات)
- Google Colab + Google Drive (لحفظ أفضل وزن)

## كيف يعمل الكود (Pipeline)

### 1) ربط Google Drive
في البداية:
- `drive.mount('/content/drive')`

ثم إنشاء مجلد لحفظ الموديل:
- `/content/drive/MyDrive/SignLanguageProject/`

### 2) تنزيل البيانات من Kaggle
الـNotebook يطلب منك رفع ملف `kaggle.json` ثم:
- إعداد `~/.kaggle/kaggle.json`
- `kaggle datasets download -d grassknoted/asl-alphabet`
- فك الضغط إلى `./asl_data`

### 3) تجهيز البيانات + Augmentation
الدالة: `prepare_pro_data` تستخدم `torchvision.transforms`:
- Resize إلى `224x224`
- `RandomHorizontalFlip`
- `RandomRotation`
- `ColorJitter`
- Normalize (قيم ImageNet)

ثم تحميل البيانات عبر:
- `datasets.ImageFolder(root=data_dir)`

وتقسيمها:
- 80% train
- 20% validation

### 4) بناء النموذج (Transfer Learning)
الدالة: `build_pro_model`:
- استخدام `resnet18(pretrained=True)`
- تجميد كل طبقات الـbackbone (`requires_grad = False`)
- استبدال `fc` بطبقات تصنيف جديدة (Dropout + Linear + ReLU)

### 5) إعداد التدريب
- Loss: `CrossEntropyLoss`
- Optimizer: `AdamW` على طبقات `fc` فقط
- Scheduler: `ReduceLROnPlateau` (يقلل LR عندما تتوقف الدقة عن التحسن)

### 6) التدريب وحفظ أفضل نموذج
الدالة: `train_pro`:
- حلقة تدريب + حساب train accuracy
- حساب validation accuracy
- حفظ أفضل وزن إلى:
  - `/content/drive/MyDrive/SignLanguageProject/best_sign_lang_model.pth`

### 7) التقييم
الدالة: `evaluate_pro`:
- رسم Confusion Matrix
- طباعة `classification_report`

### 8) واجهة Gradio للتجربة
يوجد كود يبني واجهة:
- input: صورة من `upload` أو `webcam`
- output: أعلى 3 فئات (top-3)

ويحاول أيضًا إيجاد ملف الموديل من عدة مسارات محتملة.

## التشغيل (على Google Colab)
1) افتح `Sign_Language_Recognition_.ipynb` على Colab.
2) فعّل GPU (اختياري لكنه أسرع).
3) ارفع `kaggle.json` عند الطلب.
4) شغّل الخلايا بالترتيب لتنزيل الداتا ثم التدريب.
5) جرّب واجهة Gradio في النهاية.

## اقتراح اسم مجلد أوضح
الاسم الحالي يحتوي أسماء. أسماء مقترحة:
- `asl-alphabet-recognition-resnet18`
- `sign-language-recognition-pytorch-gradio`
- `asl-image-classification-transfer-learning`
