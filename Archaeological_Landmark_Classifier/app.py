
import streamlit as st
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms
from pathlib import Path
import logging

# استيراد مكونات المشروع
from landmark_components import LandmarkModel, LandmarkDataset
from train_landmark_pro import get_config

# --------------------------------------------------------------------------
# تهيئة الصفحة
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Landmark Recognizer 🤖",
    page_icon="🏛️",
    layout="centered"
)

# --------------------------------------------------------------------------
# تحميل الموديل (يتم التحميل مرة واحدة فقط)
# --------------------------------------------------------------------------
@st.cache_resource
def load_model_resources():
    config = get_config()
    device = torch.device(config['training']['device'])
    
    # تحميل الكلاسات (سريع)
    temp_dataset = LandmarkDataset(root_dir=config['paths']['data_root'], split='train', transform=None)
    classes = temp_dataset.classes
    
    # بناء الموديل
    model = LandmarkModel(num_classes=len(classes), backbone=config['model_params']['backbone'], pretrained=False)
    
    # تحميل الأوزان
    weights_path = Path(config['paths']['save_dir']) / "best_landmark_model.pth"
    if weights_path.exists():
        state_dict = torch.load(weights_path, map_location=device)
        # Fix for missing 'backbone.' prefix in saved weights
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('features.') or k.startswith('classifier.'):
                new_state_dict[f'backbone.{k}'] = v
            else:
                new_state_dict[k] = v
        
        try:
            model.load_state_dict(new_state_dict, strict=False)
            print("✅ Weights Loaded Successfully")
        except RuntimeError as e:
            st.error(f"❌ Error loading weights: {e}")
            return None, None, None, None
    else:
        st.error(f"❌ Weights file not found: {weights_path}")
        return None, None, None, None
        
    model.to(device)
    model.eval()
    
    # تجهيز المعالجة
    transform = transforms.Compose([
        transforms.Resize((config['model_params']['img_size'], config['model_params']['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=config['transforms']['mean'], std=config['transforms']['std'])
    ])
    
    return model, classes, transform, device

# --------------------------------------------------------------------------
# الواجهة الرئيسية
# --------------------------------------------------------------------------
st.title("🏛️ Landmark Recognition AI")
st.write("### Smart Archaeological Site Detector")
st.write("---")

# تحميل الموديل
with st.spinner("⏳ Loading AI Model..."):
    model, classes, transform, device = load_model_resources()

if model is not None:
    # رفع الصورة
    uploaded_file = st.file_uploader("📤 Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # عرض الصورة
        image = Image.open(uploaded_file).convert('RGB')
        # use_column_width is deprecated, using width parameters handled by streamlit automatically or simply True
        st.image(image, caption='Uploaded Image', use_column_width=True)
        
        st.write("---")
        st.write("### 🔍 Analysis Results")
        
        # التوقع
        img_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            
            # أفضل احتمال
            top_prob, top_idx = probs.max(1)
            confidence = top_prob.item() * 100
            prediction = classes[top_idx.item()]
            
            # أفضل 5 احتمالات للرسم البياني
            top5_prob, top5_idx = torch.topk(probs, 5)
            top5_probs = top5_prob.cpu().numpy()[0] * 100
            top5_classes = [classes[idx.item()] for idx in top5_idx[0]]
            
        # عرض النتيجة الرئيسية بشكل جميل
        st.success(f"**Description:** {prediction}")
        st.info(f"**Confidence:** {confidence:.2f}%")
        
        # رسم بياني للاحتمالات
        st.write("#### 📊 Confidence Levels")
        chart_data = pd.DataFrame({
            "Landmark": top5_classes,
            "Confidence (%)": top5_probs
        })
        st.bar_chart(chart_data.set_index("Landmark"))
        
else:
    st.error("Could not load the model. Please check the logs.")
