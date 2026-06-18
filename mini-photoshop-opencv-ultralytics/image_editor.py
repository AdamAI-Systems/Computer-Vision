import cv2
from PIL import Image, ImageEnhance
import numpy as np
from ultralytics import YOLO
import shutil
class ImageEditor:
    def __init__(self):
        self.img = None
        self.pimg =None
        self.display_image = None
        self.history = []     
        self.crop_area = None   
        self.rect_id = None    

    def load_image(self, file_path):
        """تحميل الصورة وتحديثها في الكائن"""
        try:
            self.img = cv2.imread(file_path)
            self.pimg = self.img
            if self.img is None:
                raise ValueError("Failed to load image. Invalid file or format.")
            # تحويل الصورة إلى RGB للتوافق مع PIL
            self.img = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
            self.history.clear()  # مسح السجل عند تحميل صورة جديدة
            return self.img
        except Exception as e:
            print(f"Error loading image: {e}")
            self.img = None
            return None

    def save_to_history(self):
        """حفظ نسخة من الصورة الحالية في السجل"""
        if self.img is not None:
            self.history.append(self.img.copy())
        
        else:
            print("No image loaded to save to history.")

    def apply_grayscale(self):
        """تطبيق تأثير التدرج الرمادي"""
        if self.img is not None:
            self.save_to_history()
            try:
                gray_img = cv2.cvtColor(self.img, cv2.COLOR_RGB2GRAY)
                self.img = gray_img
                return gray_img
            except Exception as e:
                print(f"Error applying grayscale: {e}")
        return None

    def apply_blur(self):
        """تطبيق تأثير التمويه"""
        if self.img is not None:
            self.save_to_history()
            try:
                blur_img = cv2.GaussianBlur(self.img, (15, 15), 0)
                self.img = blur_img
                return blur_img
            except Exception as e:
                print(f"Error applying blur: {e}")
        return None

    def rotate_image(self):
        """تدوير الصورة بزاوية 90 درجة باتجاه عقارب الساعة"""
        if self.img is not None:
            self.save_to_history()
            try:
                rotated_img = cv2.rotate(self.img, cv2.ROTATE_90_CLOCKWISE)
                self.img = rotated_img
                return rotated_img
            except Exception as e:
                print(f"Error rotating image: {e}")
        return None

    def flip_image(self):
        """قلب الصورة أفقياً"""
        if self.img is not None:
            self.save_to_history()
            try:
                flipped_img = cv2.flip(self.img, 1)
                self.img = flipped_img
                return flipped_img
            except Exception as e:
                print(f"Error flipping image: {e}")
        return None

    def edge_detection(self):
        """تطبيق كشف الحواف باستخدام خوارزمية Canny"""
        if self.img is not None:
            self.save_to_history()
            try:
                gray_img = cv2.cvtColor(self.img, cv2.COLOR_RGB2GRAY)
                edges = cv2.Canny(gray_img, 100, 200)
                self.img = edges
                return edges
            except Exception as e:
                print(f"Error applying edge detection: {e}")
        return None

    def adjust_brightness(self, value):
        """ضبط السطوع باستخدام عامل تعديل"""
        if self.img is not None:
            self.save_to_history()
            try:
                # تحويل الصورة إلى PIL للتمكن من تعديل السطوع
                pil_img = Image.fromarray(self.img)
                enhancer = ImageEnhance.Brightness(pil_img)
                enhanced_img = enhancer.enhance(float(value))
                # تحويل الصورة المعدلة إلى NumPy للتوافق مع بقية البرنامج
                return np.array(enhanced_img)
            except Exception as e:
                print(f"Error adjusting brightness: {e}")
        return None

    def crop(self, left, top, right, bottom):
        """اقتصاص جزء من الصورة بناءً على الإحداثيات المحددة"""
        if self.img is not None:
            self.save_to_history()
            try:
                cropped_image = self.img[top:bottom, left:right]  # اقتصاص الصورة باستخدام الإحداثيات              
                self.save_to_history()  # حفظ التغييرات في التاريخ
                self.img = cropped_image 
                self.crop_area = None                      # تحديث الصورة بعد القص
                return cropped_image
            except Exception as e:
                print(f"Error cropping image: {e}")
        return None

    def segment_image(self):
        """تطبيق عملية تقسيم الصورة باستخدام خوارزمية معينة (مثل Otsu Thresholding أو K-means)"""
        if self.img is not None:
            self.save_to_history()
            try:
                # تحويل الصورة إلى مستوى الرمادي (Gray Scale)
                gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
                _, segmented_image = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                self.save_to_history()  # حفظ الصورة الأصلية في حالة التراجع
                self.img = segmented_image
                return segmented_image
            except Exception as e:
                print(f"Error during segmentation: {e}")
        return None

    def kmeans_segmentation(self):
        if self.img is not None:
            self.save_to_history()
            image = self.img
            try:        

                Z = image.reshape((-1, 1))  # تحويل الصورة إلى مصفوفة أحادية الأبعاد
                Z = np.float32(Z)

                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
                _, labels, centers = cv2.kmeans(Z, 2, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

                segmented_image = centers[labels.flatten()].reshape(image.shape)
                self.save_to_history()  # حفظ الصورة الأصلية في حالة التراجع
                self.img = segmented_image

                return segmented_image
            except Exception as e:
                print(f"Error during segmentation: {e}")
        return None    
                
    def segment_yolo(self):
        if self.img is not None:
            self.save_to_history()
            try:
                self.save_to_history()  # حفظ الصورة الأصلية في حالة التراجع

                folder_path = "runs\segment\predict"
                shutil.rmtree(folder_path)
                print(f"تم حذف المجلد: {folder_path}")    

                # model = YOLO('yolov8n.pt')
                model = YOLO('yolov8n-seg.pt')
                # rt = model.predict(source= self.pimg,conf=0.85,save=True,iou=0.5 )
                results = model.predict(
                    source=self.pimg,
                    conf=0.2,
                    iou=0.4,
                    save=True,
                    show_labels=False,
                    show_conf=False,
                    line_width=1,
                    # save_dir="path/to/save/directory"  # تحديد المسار لحفظ الصورة
                )

                img_yolo = cv2.imread("runs\segment\predict\image0.jpg")
                if img_yolo is None:
                    raise ValueError("Failed to load image. Invalid file or format.")
                segmented_image = cv2.cvtColor(img_yolo, cv2.COLOR_BGR2RGB)
                self.img = segmented_image

                return segmented_image
            except Exception as e:
                print(f"Error during segmentation: {e}")
        return None    