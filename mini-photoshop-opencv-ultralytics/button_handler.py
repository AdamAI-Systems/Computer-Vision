from tkinter import filedialog, messagebox
from PIL import ImageTk

class ButtonHandler:
    def __init__(self, editor, ui):
        self.editor = editor
        self.ui = ui
        self.canvas = None
        self.start_x = self.start_y = None
        self.crop_area = None  # لحفظ إحداثيات منطقة القص

    def set_canvas(self, canvas):
        """تعيين الـ Canvas وتحديد الأحداث المرتبطة به."""
        self.canvas = canvas
        self.canvas.bind("<ButtonPress-1>", self.on_click)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

    def load_image(self):
        """تحميل صورة وتحديث واجهة المستخدم."""
        try:
            file_path = filedialog.askopenfilename(title="Select an Image", filetypes=[("Image Files", "*.jpg;*.png;*.jpeg")])
            if file_path:
                self.editor.load_image(file_path)
                self.ui.update_display_image(self.editor.img)
            else:
                messagebox.showwarning("Warning", "No image selected!")
        except Exception as e:
            print(f"Error loading image: {e}")
            messagebox.showerror("Error", "Failed to load the image.")

    def save_image(self):
        """حفظ الصورة الحالية."""
        try:
            if self.editor.display_image:
                pil_image = ImageTk.getimage(self.editor.display_image)
                file_path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg")])
                if file_path:
                    pil_image.save(file_path)
            else:
                messagebox.showwarning("Warning", "No image to save!")
        except Exception as e:
            print(f"Error saving image: {e}")
            messagebox.showerror("Error", "Failed to save the image.")

    def apply_grayscale(self):
        """تحويل الصورة إلى تدرجات اللون الرمادي."""
        try:
            grayscale_img = self.editor.apply_grayscale()
            if grayscale_img is not None:
                self.ui.update_display_image(grayscale_img, mode="L")
        except Exception as e:
            print(f"Error applying grayscale: {e}")
            messagebox.showerror("Error", "Failed to apply grayscale.")

    def apply_blur(self):
        """تطبيق تأثير التمويه على الصورة."""
        try:
            blurred_img = self.editor.apply_blur()
            if blurred_img is not None:
                self.ui.update_display_image(blurred_img)
        except Exception as e:
            print(f"Error applying blur: {e}")
            messagebox.showerror("Error", "Failed to apply blur.")

    def rotate_image(self):
        """تدوير الصورة بمقدار 90 درجة."""
        try:
            rotated_img = self.editor.rotate_image()
            if rotated_img is not None:
                self.ui.update_display_image(rotated_img)
        except Exception as e:
            print(f"Error rotating image: {e}")
            messagebox.showerror("Error", "Failed to rotate image.")

    def flip_image(self):
        """قلب الصورة أفقيًا."""
        try:
            flipped_img = self.editor.flip_image()
            if flipped_img is not None:
                self.ui.update_display_image(flipped_img)
        except Exception as e:
            print(f"Error flipping image: {e}")
            messagebox.showerror("Error", "Failed to flip image.")

    def edge_detection(self):
        """تطبيق كشف الحواف على الصورة."""
        try:
            edges_img = self.editor.edge_detection()
            if edges_img is not None:
                self.ui.update_display_image(edges_img, mode="L")
        except Exception as e:
            print(f"Error applying edge detection: {e}")
            messagebox.showerror("Error", "Failed to apply edge detection.")

    def undo(self):
        """التراجع عن آخر عملية باستخدام `history`."""
        try:
            if self.editor.history:
                self.editor.img = self.editor.history.pop()
                self.ui.update_display_image(self.editor.img)
            else:
                return
                # messagebox.showwarning("Warning", "No previous actions to undo!")
        except Exception as e:
            print(f"Error undoing action: {e}")
            messagebox.showerror("Error", "Failed to undo action.")

    def apply_crop(self):
        """تطبيق عملية القص على الصورة باستخدام إحداثيات منطقة القص."""
        try:
            if self.editor.crop_area:
                left, top, right, bottom = self.editor.crop_area
                cropped_image = self.editor.crop(left, top, right, bottom)
                if cropped_image is not None:
                    self.ui.update_display_image(cropped_image)  # تحديث الواجهة بعد القص
            else:
                messagebox.showwarning("Warning", "No crop area selected!")  # إذا لم يتم تحديد المنطقة
        except Exception as e:
            print(f"Error applying crop: {e}")
            messagebox.showerror("Error", "Failed to apply crop.")  # رسالة خطأ إذا فشلت العملية

    def adjust_brightness(self, value):
        """ضبط سطوع الصورة بناءً على القيمة المقدمة."""
        try:
            enhanced_img = self.editor.adjust_brightness(float(value))
            if enhanced_img is not None:
                self.ui.update_display_image(enhanced_img)
        except Exception as e:
            print(f"Error adjusting brightness: {e}")
            messagebox.showerror("Error", "Failed to adjust brightness.")

    # أحداث الـ Canvas المرتبطة بعملية القص
    def on_click(self, event):
        """تحديد بداية منطقة القص عند النقر على Canvas."""
        self.start_x = event.x
        self.start_y = event.y
        if self.editor.rect_id:
            self.canvas.delete(self.editor.rect_id)
        self.editor.rect_id = self.canvas.create_rectangle(self.start_x, self.start_y, self.start_x, self.start_y, outline="red", width=2)

    def on_drag(self, event):
        """تحديث مستطيل منطقة القص أثناء السحب."""
        self.canvas.coords(self.editor.rect_id, self.start_x, self.start_y, event.x, event.y)
    def on_release(self, event):
        """دالة التعامل مع إطلاق زر الفأرة"""
        end_x = event.x
        end_y = event.y
        left = min(self.start_x, end_x)
        top = min(self.start_y, end_y)
        right = max(self.start_x, end_x)
        bottom = max(self.start_y, end_y)
        
        # تعيين المنطقة المقطوعة
        self.editor.crop_area = (left, top, right, bottom)
        print(f"Crop area set to: {self.editor.crop_area}")  # (اختياري) تتبع الإحداثيات

 
    def apply_segmentation(self):
        """تطبيق عملية التقسيم على الصورة"""
        try:
            segmented_image = self.editor.kmeans_segmentation()
            # segmented_image = self.editor.segment_image()
            if segmented_image is not None:
                self.ui.update_display_image(segmented_image, mode="RGB")  # تحديث الصورة المعروضة على الواجهة
        except Exception as e:
            print(f"Error applying segmentation: {e}")
            messagebox.showerror("Error", "Failed to apply segmentation.")

    def segAI(self):
        try:
            segmented_image = self.editor.segment_yolo()
            if segmented_image is not None:
                self.ui.update_display_image(segmented_image)  # تحديث الصورة المعروضة على الواجهة
        except Exception as e:
            print(f"Error applying segmentation: {e}")
            messagebox.showerror("Error", "Failed to apply segmentation.")

    def segI(self):
        print("welcom")
        return        

