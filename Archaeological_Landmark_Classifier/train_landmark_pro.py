
import os
import torch
import torch.nn as nn
import torch.optim as optim
import logging
import numpy as np
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision import transforms

from landmark_components import LandmarkDataset, LandmarkModel

def get_config():
    config_dict = {
        'project_info': {
            'project': 'Landmark_Recognition_Pro',
            'run_name': 'VGG19_Final'
        },
        'paths': {
            'data_root': "f:/المحاضرات/مستوى رابع ترم ثاني/شبكات عصبيه/lab1/archive",
            'save_dir': "f:/المحاضرات/مستوى رابع ترم ثاني/شبكات عصبيه/lab1/models",
        },
        'training': {
            'epochs': 50,
            'batch_size': 32,
            'learning_rate': 1e-4, 
            'weight_decay': 1e-4,
            'num_workers': 0, 
            'device': "cuda" if torch.cuda.is_available() else "cpu"
        },
        'model_params': {
            'backbone': 'vgg19',
            'pretrained': True,
            'img_size': 224
        },
        'transforms': {
            'mean': [0.485, 0.456, 0.406], 
            'std': [0.229, 0.224, 0.225]
        }
    }
    return config_dict

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True

def train_one_epoch(model, loader, criterion, optimizer, device, epoch_num):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(loader, desc=f"Epoch {epoch_num} [Train]", leave=False)
    
    for images, labels in progress_bar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        progress_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100.*correct/total:.2f}%")
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    
    return {'train_loss': epoch_loss, 'train_acc': epoch_acc}

def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(loader, desc="[Valid]", leave=False)
    
    with torch.no_grad():
        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    
    return {'val_loss': epoch_loss, 'val_acc': epoch_acc}

def main_training_loop():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')
    logging.info("Starting Landmark Training Session...")
    
    config = get_config()
    set_seed(42)
    device = torch.device(config['training']['device'])
    
    save_path = Path(config['paths']['save_dir'])
    save_path.mkdir(parents=True, exist_ok=True)
    
    train_tsfm = transforms.Compose([
        transforms.Resize((config['model_params']['img_size'] + 32, config['model_params']['img_size'] + 32)), 
        transforms.RandomCrop((config['model_params']['img_size'], config['model_params']['img_size'])),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=config['transforms']['mean'], std=config['transforms']['std'])
    ])

    val_tsfm = transforms.Compose([
        transforms.Resize((config['model_params']['img_size'], config['model_params']['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=config['transforms']['mean'], std=config['transforms']['std'])
    ])
    
    logging.info("Loading Datasets...")
    train_dataset = LandmarkDataset(root_dir=config['paths']['data_root'], split='train', transform=train_tsfm)
    
    try:
        val_dataset = LandmarkDataset(root_dir=config['paths']['data_root'], split='valid', transform=val_tsfm, classes=train_dataset.classes)
        if len(val_dataset) == 0: raise FileNotFoundError
    except:
        logging.warning("Validation set not found. Using Test set instead.")
        val_dataset = LandmarkDataset(root_dir=config['paths']['data_root'], split='test', transform=val_tsfm, classes=train_dataset.classes)

    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True, num_workers=config['training']['num_workers'])
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False, num_workers=config['training']['num_workers'])
    
    num_classes = len(train_dataset.classes)
    logging.info(f"Classes Found: {num_classes}")
    
    logging.info(f"Building Model: {config['model_params']['backbone']}...")
    model = LandmarkModel(num_classes=num_classes, backbone=config['model_params']['backbone'], pretrained=config['model_params']['pretrained'])
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'], weight_decay=config['training']['weight_decay'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    best_acc = 0.0
    
    print("\n" + "="*60)
    print(f"STARTING TRAINING LOOP - {config['training']['epochs']} Epochs")
    print("="*60)
    
    for epoch in range(config['training']['epochs']):
        epoch_num = epoch + 1
        
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch_num)
        val_metrics = validate_one_epoch(model, val_loader, criterion, device)
        
        scheduler.step()
        
        print(f"\nEpoch {epoch_num}/{config['training']['epochs']}")
        print(f"   Train Loss: {train_metrics['train_loss']:.4f} | Train Acc: {train_metrics['train_acc']*100:.2f}%")
        print(f"   Val Loss:   {val_metrics['val_loss']:.4f} | Val Acc:   {val_metrics['val_acc']*100:.2f}%")
        
        if val_metrics['val_acc'] > best_acc:
            best_acc = val_metrics['val_acc']
            torch.save(model.state_dict(), save_path / "best_landmark_model.pth")
            print(f"   New Best Model Saved! (Acc: {best_acc*100:.2f}%)")
            
        print("-" * 60)

    logging.info(f"Training Finished. Best Accuracy: {best_acc*100:.2f}%")
    torch.save(model.state_dict(), save_path / "final_landmark_model.pth")

if __name__ == '__main__':
    main_training_loop()
