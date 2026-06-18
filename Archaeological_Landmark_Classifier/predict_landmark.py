
import os
import torch
import logging
import numpy as np
from PIL import Image
from torchvision import transforms
from pathlib import Path

from landmark_components import LandmarkModel, LandmarkDataset
from train_landmark_pro import get_config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', datefmt='%H:%M:%S')

def load_predictor(config_path=None):
    config = get_config()
    device = torch.device(config['training']['device'])
    
    logging.info("Preparing landmark list...")
    temp_dataset = LandmarkDataset(root_dir=config['paths']['data_root'], split='train', transform=None)
    classes = temp_dataset.classes
    logging.info(f"Loaded {len(classes)} classes.")
    
    model = LandmarkModel(num_classes=len(classes), backbone=config['model_params']['backbone'], pretrained=False)
    
    weights_path = Path(config['paths']['save_dir']) / "best_landmark_model.pth"
    if not weights_path.exists():
        logging.error(f"Weights file not found at: {weights_path}")
        return None, None, None
        
    logging.info(f"Loading weights from: {weights_path.name}")
    try:
        state_dict = torch.load(weights_path, map_location=device)
    except Exception as e:
        logging.error(f"Failed to read weights file: {e}")
        return None, None, None
    
    # Check if the state_dict keys match the model structure
    first_key = list(state_dict.keys())[0]
    if first_key.startswith('backbone.'):
        try:
            model.load_state_dict(state_dict)
        except RuntimeError as e:
            logging.error(f"Failed to load weights: {e}")
            return None, None, None
    else:
        # Try loading into the backbone directly
        logging.info("Loading weights directly into backbone attributes...")
        try:
             model.backbone.load_state_dict(state_dict)
        except RuntimeError as e:
            logging.error(f"Failed to load weights into backbone: {e}")
            return None, None, None
         
    model.to(device)
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize((config['model_params']['img_size'], config['model_params']['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=config['transforms']['mean'], std=config['transforms']['std'])
    ])
    
    return model, classes, transform

def predict_image(image_path, model, classes, transform, device):
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        return

    try:
        img = Image.open(image_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device) 
        
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            
            top_prob, top_idx = probs.max(1)
            
            confidence = top_prob.item() * 100
            class_name = classes[top_idx.item()]
            
            top3_prob, top3_idx = torch.topk(probs, 3)
            
            print("\n" + "="*40)
            print(f"Prediction:  {class_name}")
            print(f"Confidence: {confidence:.2f}%")
            print("="*40)
            
            print("Top 3 Predictions:")
            for i in range(3):
                idx = top3_idx[0][i].item()
                prob = top3_prob[0][i].item() * 100
                print(f"  {i+1}. {classes[idx]:<20} : {prob:.2f}%")
            print("-" * 40 + "\n")
            
    except Exception as e:
        print(f"Error processing image: {e}")

def main():
    print("""
    ========================================
       Landmark Recognition Console
    ========================================
    """)
    
    model, classes, transform = load_predictor()
    if model is None:
        return
        
    device = next(model.parameters()).device
    
    while True:
        user_input = input("Enter image path (or 'q' to quit): ").strip()
        
        if user_input.lower() in ('q', 'exit', 'quit'):
            print("Goodbye!")
            break
            
        user_input = user_input.replace('"', '').replace("'", "")
        
        predict_image(user_input, model, classes, transform, device)

if __name__ == '__main__':
    main()
