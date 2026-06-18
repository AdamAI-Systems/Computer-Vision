from tkinter import Tk
from image_editor import ImageEditor
from ui import UI
from button_handler import ButtonHandler

def main():
    # إعداد نافذة التطبيق الأساسية
    root = Tk()
    root.title("Mini Photoshop")
    root.geometry("600x800")
    root.configure(bg="#f0f0f0")

    try:
        # إنشاء كائن معالج الصورة
        editor = ImageEditor()             

        # إنشاء كائن الواجهة (UI) 
        ui = UI(root, editor)   

        # إنشاء معالج الأزرار وتمرير كائن الواجهة (UI) إليه
        button_handl = ButtonHandler(editor, ui)  # التأكد من استخدام ButtonHandler هنا

        # ربط اللوحة (canvas) في UI مع معالج الأزرار
        button_handl.set_canvas(ui.canvas)

        # تشغيل واجهة المستخدم
        root.mainloop()
    except Exception as e:
        # في حال حدوث خطأ، إظهار رسالة
        print("An error occurred:", e)
        root.destroy()  # إنهاء التطبيق بأمان في حال حدوث خطأ غير متوقع

if __name__ == "__main__":
    main()
