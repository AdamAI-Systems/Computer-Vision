import tkinter as tk
from tkinter import ttk, Canvas, Frame, Label, Scale, messagebox
from PIL import Image, ImageTk
from button_handler import ButtonHandler

class UI:
    def __init__(self, root, editor):
        self.root = root
        self.editor = editor
        # تمرير المعاملات المطلوبة
        self.button_handler = ButtonHandler(self.editor, self)
        
        # إعداد واجهة المستخدم
        self.root.title("Mini Photoshop")
        self.root.geometry("800x600")
        self.root.configure(bg="#f4f4f4")

        self.canvas_width = 600
        self.canvas_height = 400
        self.canvas = None
        self.setup_ui()

        # تعيين canvas في معالج الأزرار ليكون متاحًا له
        self.button_handler.set_canvas(self.canvas)

    def setup_ui(self):
        """إعداد عناصر واجهة المستخدم الرئيسية"""
        main_frame = Frame(self.root, bg="#f4f4f4")
        main_frame.pack(pady=10, padx=10, fill="both", expand=True)  # تمديد النافذة حسب المحتوى

        # إطار Canvas لعرض الصورة
        canvas_frame = Frame(main_frame, bg="#f4f4f4")
        canvas_frame.grid(row=0, column=0, padx=5, pady=5 ,sticky="nsew")
        self.canvas = Canvas(canvas_frame, width=self.canvas_width, height=self.canvas_height, bg="lightgray", bd=0, highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")  # تمديد الـ Canvas في جميع الاتجاهات

        # إطار الأزرار
        buttons_frame = Frame(main_frame, bg="#f4f4f4")
        buttons_frame.grid(row=1, column=0, padx=5, pady=5, sticky="nsew")

        buttons_frameAI =Frame(main_frame, bg="#f4f4f4", padx=5, pady=5)
        buttons_frameAI.grid(row=0,column=1)
        # تخصيص شكل الأزرار
        style = ttk.Style()
        style.configure("TButton",
                        font=("Helvetica", 12),
                        padding=1,
                        relief="flat",
                        background="black",
                        foreground="black",
                        width=10,
                        height=10)
        style.map("TButton", background=[("active", "#4a69f1")])

        # تخصيص الأزرار باستخدام create_button
        self.create_button(buttons_frame, "Load Image", self.button_handler.load_image, row=0, col=0)
        self.create_button(buttons_frame, "Crop", self.button_handler.apply_crop, row=0, col=1)
        self.create_button(buttons_frame, "Blur", self.button_handler.apply_blur, row=0, col=2)
        self.create_button(buttons_frame, "Rotate 90°", self.button_handler.rotate_image, row=0, col=3)
        self.create_button(buttons_frame, "Flip Horizontal", self.button_handler.flip_image, row=0, col=4)
        self.create_button(buttons_frame, "Edge Detection", self.button_handler.edge_detection, row=1, col=0)
        self.create_button(buttons_frame, "Undo", self.button_handler.undo, row=1, col=1)
        self.create_button(buttons_frame, "Grayscale", self.button_handler.apply_grayscale, row=1, col=2)
        self.create_button(buttons_frame, "Save Image", self.button_handler.save_image, row=1, col=3)
        self.create_button(buttons_frame, "Segmentation", self.button_handler.apply_segmentation, row=1, col=4)  # زر التقسيم
        # شريط تعديل السطوع
        brightness_label = Label(buttons_frame, text="Brightness:", font=("Helvetica", 7), bg="#f4f4f4")
        brightness_label.grid(row=2, column=0, pady=10, sticky="w")
        self.brightness_scale = Scale(
            buttons_frame, from_=0.5, to=2.0, resolution=0.1,
            orient=tk.HORIZONTAL, command=self.button_handler.adjust_brightness,
            bg="#e2e6f1", troughcolor="#dcdcdc", sliderlength=20
        )
        self.brightness_scale.set(1.0)  # تعيين القيمة الافتراضية للسطوع
        self.brightness_scale.grid(row=2, column=1, columnspan=3, pady=5, sticky="ew")
        
        self.create_button(buttons_frameAI,"segAI",self.button_handler.segAI,row=0,col=0)
        self.create_button(buttons_frameAI,"segI",self.button_handler.segI,row=1,col=0)
        # تأكد من أن الأزرار تتوزع بشكل جيد على الأعمدة
        # buttons_frame.grid_columnconfigure(0, weight=1)
        # buttons_frame.grid_columnconfigure(1, weight=1)
        # buttons_frame.grid_columnconfigure(2, weight=1)
        # buttons_frame.grid_columnconfigure(3, weight=1)

    def create_button(self, frame, text, command, row, col):
        """دالة مساعدة لإنشاء زر وتحديد موقعه"""
        try:
            button = ttk.Button(frame, text=text, command=command)
            button.grid(row=row, column=col, padx=5, pady=5, sticky="ew")
        except Exception as e:
            print(f"Error creating button '{text}': {e}")

    def update_display_image(self, img_data, mode="RGB"):
        try:
            if img_data is None:
                print("No image data to display.")
                return

            # تحويل الصورة إلى PIL Image
            pil_img = Image.fromarray(img_data, mode=mode) if not isinstance(img_data, Image.Image) else img_data

            # تعديل حجم الصورة لتناسب حجم الـ Canvas
            img_ratio = pil_img.width / pil_img.height
            canvas_ratio = self.canvas_width / self.canvas_height
            if img_ratio > canvas_ratio:
                new_width = self.canvas_width
                new_height = int(self.canvas_width / img_ratio)
            else:
                new_height = self.canvas_height
                new_width = int(self.canvas_height * img_ratio)

            resized_img = pil_img.resize((new_width, new_height), Image.LANCZOS)
            self.editor.display_image = ImageTk.PhotoImage(resized_img)

            # تحديث صورة الـ Canvas
            self.canvas.create_image(0, 0, anchor=tk.NW, image=self.editor.display_image)
        except Exception as e:
            print(f"Error updating display image: {e}")
            self.editor.img = self.editor.history.pop()
            messagebox.showerror("Error", "Failed to display the image.")

