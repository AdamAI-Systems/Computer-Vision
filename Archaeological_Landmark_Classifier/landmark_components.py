import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import models
from pathlib import Path
from PIL import Image

# ==============================================================================
# كلاس معالجة البيانات (Dataset Class)
# هذا الكلاس مسؤول عن قراءة الصور والبيانات من المجلدات وتجهيزها للتدريب
# ==============================================================================
class LandmarkDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None, classes=None):
        """
        دالة البناء (Constructor):
        - root_dir: المسار الرئيسي للمجلد (archive).
        - split: نوع البيانات المطلوب (train, valid, test).
        - transform: عمليات المعالجة على الصورة (تغيير الحجم، تطبيع الألوان...).
        - classes: قائمة الفئات (اختياري) لضمان توحيد الترتيب بين التدريب والاختبار.
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        
        # تحديد مسار الصور وملفات النصوص بناءً على نوع الـ split
        self.images_dir = self.root_dir / split / 'images'
        self.labels_dir = self.root_dir / split / 'labelTxt'
        
        # التأكد من أن المجلدات موجودة فعلاً
        if not self.images_dir.exists():
            print(f"⚠️ Warning: Directory not found: {self.images_dir}")
            self.image_files = []
        else:
            # جمع كل ملفات الصور (jpg, jpeg, png)
            self.image_files = sorted([
                f for f in self.images_dir.glob('*') 
                if f.suffix.lower() in ['.jpg', '.jpeg', '.png']
            ])
            
        # 1. تحديد الفئات (Classes)
        # إذا تم تمرير القائمة من الخارج (مثل وقت الاختبار)، نستخدمها كما هي
        if classes is not None:
             self.classes = classes
        else:
             # إذا لم تمرر، نقوم باستكشافها بأنفسنا من ملفات النصوص
             self.classes = self._find_classes_from_txt()
        
        # إنشاء خريطة لتحويل اسم المعلم (نص) إلى رقم (Index)
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        # [تصفية البيانات]
        # نحذف أي صورة تحتوي على صنف غير معروف (غير موجود في قائمة الـ classes)
        # هذا يمنع الأخطاء أثناء اختبار الموديل
        if classes is not None:
            initial_count = len(self.image_files)
            self.image_files = [
                img for img in self.image_files 
                if self._get_label_name(img) in self.class_to_idx
            ]
            final_count = len(self.image_files)
            if initial_count != final_count:
                print(f"ℹ️ Filtered dataset '{split}': {initial_count} -> {final_count} images (kept only known classes).")

    def _find_classes_from_txt(self):
        """
        دالة مساعدة: تقرأ جميع ملفات النصوص (.txt) لاستخراج أسماء المعالم الأثرية.
        تعيد قائمة بجميع الأسماء الفريدة مرتبة أبجدياً.
        """
        found_classes = set()
        # نفحص مجلد النصوص في 'train' دائماً لنحصل على القائمة الكاملة
        search_dir = self.root_dir / 'train' / 'labelTxt'
        if not search_dir.exists():
            return []
            
        for txt_file in search_dir.glob('*.txt'):
            cls_name = self._parse_txt_file(txt_file)
            if cls_name:
                found_classes.add(cls_name)
        
        return sorted(list(found_classes))

    def _parse_txt_file(self, txt_path):
        """
        تقرأ ملف نصي واحد وتستخرج اسم المعلم منه.
        """
        try:
            with open(txt_path, 'r') as f:
                content = f.read().strip()
                # تحليل النص للبحث عن الاسم
                # نفترض أن الاسم هو الجزء النصي بعد الأرقام
                parts = content.split()
                for part in reversed(parts):
                    if part.isalpha() or '-' in part or '_' in part:
                         if not part.replace('.', '').isdigit():
                             return part
        except:
            return None
        return None

    def _get_label_name(self, img_path):
        """
        تأخذ مسار الصورة وتبحث عن ملف النص المقابل لها لمعرفة اسم المعلم.
        """
        txt_name = img_path.stem + '.txt'
        txt_path = self.labels_dir / txt_name
        if txt_path.exists():
            return self._parse_txt_file(txt_path)
        return None

    def __len__(self):
        """
        تعيد العدد الكلي للصور في هذه المجموعة.
        """
        return len(self.image_files)

    def __getitem__(self, idx):
        """
        الدالة الأساسية التي تستدعيها PyTorch للحصول على صورة واحدة أثناء التدريب.
        Steps:
        1. قراءة الصورة.
        2. تحويل الصورة (Resize/Normalize).
        3. قراءة التصنيف (Label) وتحويله لرقم.
        """
        img_path = self.image_files[idx]
        
        # 1. تحميل الصورة
        image = Image.open(img_path).convert('RGB')
        
        # 2. تطبيق المعالجة (Transforms)
        if self.transform:
            image = self.transform(image)
            
        # 3. الحصول على الصنف (Label)
        label_name = self._get_label_name(img_path)
        
        # إذا لم نجد ملف نصي للصورة، نعتبرها تابعة لأول صنف (لتفادي الكراش)
        if label_name is None or label_name not in self.class_to_idx:
            label_idx = 0 
        else:
            label_idx = self.class_to_idx[label_name]
            
        return image, torch.tensor(label_idx, dtype=torch.long)

# ==============================================================================
# كلاس بناء الموديل (Model Class)
# ==============================================================================
class LandmarkModel(nn.Module):
    def __init__(self, num_classes, backbone='vgg19', pretrained=True):
        """
        بناء الشبكة العصبية:
        - num_classes: عدد المعالم الأثرية (المخرجات).
        - backbone: نوع الموديل الأساسي (vgg19 أو resnet50).
        - pretrained: هل نستخدم الخبرة السابقة (Weights) أم نبدأ من الصفر؟
        """
        super(LandmarkModel, self).__init__()
        
        # اختيار الموديل الأساسي (العمود الفقري)
        if backbone == 'vgg19':
            # تحميل VGG19
            self.backbone = models.vgg19(weights=models.VGG19_Weights.DEFAULT if pretrained else None)
            input_features = self.backbone.classifier[0].in_features # حجم المخرجات من الـ backbone
            
            # [تجميد الطبقات]
            # نجمد الطبقات لنحافظ على المعلومات التي تعلمها الموديل سابقاً
            for param in self.backbone.features.parameters():
                param.requires_grad = False
                
            # [استبدال المصنف]
            # نحذف مصنف VGG19 القديم (الذي يخرج 1000 صنف) ونضع مصنف خاص بنا (21 صنف)
            # تصحيح: الموديل المحفوظ تم تدريبه بطبقات حجم 512 وليس 4096
            self.backbone.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(25088, 512), # الطبقة الأولى الكاملة (تعديل لتطابق الموديل المحفوظ)
                nn.ReLU(),             # دالة التنشيط
                nn.Dropout(0.5),       # للإلغاء العشوائي (تقليل الحفظ الصم)
                nn.Linear(512, 512),   # الطبقة الثانية
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(512, num_classes) # الطبقة النهائية (عدد المخارج = عدد المعالم)
            )
            
        elif backbone == 'resnet50':
             self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
             num_ftrs = self.backbone.fc.in_features
             self.backbone.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        """
        طريق مرور البيانات (Forward Pass) داخل الشبكة.
        """
        return self.backbone(x)
