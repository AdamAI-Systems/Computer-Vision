# Traffic Sign Classification (GTSRB) + Streamlit Demo

## فكرة المشروع
هذا المشروع يطبق نظام **تصنيف إشارات المرور** باستخدام شبكة عصبية تلافيفية (CNN) مدربة على بيانات **German Traffic Sign Recognition Benchmark (GTSRB)** بعدد **43 فئة**.

المشروع يحتوي على:
- Notebook لتدريب النموذج ومعالجة البيانات.
- نموذج مدرب جاهز `traffic_sign_model.h5`.
- تطبيق Streamlit (`app.py` و `app_v02.py`) لرفع صورة/التقاطها بالكاميرا، ثم إظهار:
  - اسم الإشارة بالعربي
  - نسبة الثقة
  - Grad-CAM (خريطة توضح أين ركز النموذج)
  - تنبيه صوتي عربي باستخدام `gTTS`

## الملفات
داخل `Project_NN_Traffic-Sign-Classifier-main/`:
- `Traffic_Sign_Classifier.ipynb`
  - Notebook التدريب/التقييم والتجارب.
- `traffic_sign_model.h5`
  - النموذج المدرب.
- `app.py`
  - تطبيق Streamlit (واجهة “فاخرة” + سجل history + خريطة + tabs).
- `app_v02.py`
  - نسخة أبسط من التطبيق.
- `requirements.txt`
  - الاعتماديات اللازمة للتشغيل.
- `german-traffic-signs/`
  - بيانات المشروع (يتم تنزيلها أيضًا داخل الـNotebook عبر git clone).

وفي جذر المجلد `cc/`:
- `نظام_تصنيف_إشارات_المرور_باستخدام_التعلم_العميق.pdf`
  - تقرير/شرح للمشروع.

## كيف يعمل الـNotebook (ملخص)
1) **تحميل البيانات**
- يقوم بـ `git clone` لمستودع `german-traffic-signs`.
- يقرأ ملفات pickle:
  - `train.p`, `valid.p`, `test.p`

2) **المعالجة المسبقة**
- تحويل إلى Grayscale
- Histogram Equalization
- Normalization إلى `[0..1]`
- إعادة تشكيل البيانات إلى `(32, 32, 1)`

3) **Data Augmentation**
- `ImageDataGenerator` مع shift/zoom/shear/rotation

4) **النموذج**
- CNN بسيط طبقات Conv/MaxPool ثم Dense
- loss: `categorical_crossentropy`

5) **التدريب والتقييم**
- تدريب باستخدام generator
- تقييم على test set (الدقة الظاهرة في الـNotebook ~ 96%)
- رسم منحنيات loss/accuracy
- طباعة confusion matrix + classification report

## تشغيل تطبيق Streamlit
### 1) تثبيت المتطلبات
من داخل المجلد `Project_NN_Traffic-Sign-Classifier-main`:
- ثبّت المتطلبات من `requirements.txt`

### 2) تشغيل التطبيق
- لتشغيل النسخة الرئيسية:
  - `streamlit run app.py`
- لتشغيل النسخة المبسطة:
  - `streamlit run app_v02.py`

### ملاحظة مهمة
يجب أن يكون الملف `traffic_sign_model.h5` في **نفس مجلد** `app.py` لأن التطبيق يحمل النموذج بهذا السطر:
- `tf.keras.models.load_model('traffic_sign_model.h5')`

## اقتراح اسم مجلد أوضح
الاسم الحالي `cc` غير وصفي. أسماء مقترحة:
- `traffic-sign-classifier-streamlit`
- `gtsrb-traffic-sign-classification`
- `traffic-sign-ai-demo`
