"""
Step 2 (IMPROVED): Fine-tune ResNet18 with Class Imbalance Fixes

Improvements over original:
1. Weighted Loss Function (3x weight for NORMAL class)
2. More epochs (30 instead of 10)
3. Early stopping (patience=5)
4. Better data augmentation
5. Learning rate scheduling
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from pathlib import Path
from tqdm import tqdm
import time
import numpy as np

def get_data_loaders(batch_size=32):
    """Create data loaders with improved augmentation."""
    
    # Enhanced data augmentation for training
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # No augmentation for validation/test
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    train_dataset = datasets.ImageFolder('data/chest_xray/train', transform=train_transform)
    val_dataset = datasets.ImageFolder('data/chest_xray/val', transform=test_transform)
    test_dataset = datasets.ImageFolder('data/chest_xray/test', transform=test_transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    print(f"✓ Training samples: {len(train_dataset)}")
    print(f"✓ Validation samples: {len(val_dataset)}")
    print(f"✓ Test samples: {len(test_dataset)}")
    print(f"✓ Classes: {train_dataset.classes}")
    
    # Calculate class distribution
    targets = train_dataset.targets
    class_counts = np.bincount(targets)
    print(f"\n📊 Class Distribution:")
    for i, (class_name, count) in enumerate(zip(train_dataset.classes, class_counts)):
        percentage = count / len(targets) * 100
        print(f"   {class_name}: {count} ({percentage:.1f}%)")
    
    return train_loader, val_loader, test_loader, train_dataset.classes

def create_model(num_classes=2):
    """Load pre-trained ResNet18 and modify for binary classification."""
    
    print("\n📦 Loading pre-trained ResNet18...")
    model = models.resnet18(pretrained=True)
    
    # Modify final layer for binary classification
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    
    print(f"✓ Model modified for {num_classes} classes")
    return model

def train_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc="Training", leave=False)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{running_loss/total:.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

def validate(model, loader, criterion, device, desc="Validation"):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Per-class accuracy
    correct_by_class = {0: 0, 1: 0}
    total_by_class = {0: 0, 1: 0}
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc=desc, leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Track per-class accuracy
            for label, pred in zip(labels.cpu().numpy(), predicted.cpu().numpy()):
                total_by_class[label] += 1
                if label == pred:
                    correct_by_class[label] += 1
    
    val_loss = running_loss / total
    val_acc = 100. * correct / total
    
    # Calculate per-class accuracies
    class_accs = {}
    for cls in [0, 1]:
        if total_by_class[cls] > 0:
            class_accs[cls] = 100. * correct_by_class[cls] / total_by_class[cls]
        else:
            class_accs[cls] = 0.0
    
    return val_loss, val_acc, class_accs

class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve."""
    def __init__(self, patience=5, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

def train_model(num_epochs=30, batch_size=32, learning_rate=0.001):
    """Main training function with improvements."""
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*70}")
    print(f"🚀 IMPROVED TRAINING WITH CLASS IMBALANCE FIXES")
    print(f"{'='*70}")
    print(f"\n💻 Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Load data
    print(f"\n📊 Loading dataset...")
    train_loader, val_loader, test_loader, class_names = get_data_loaders(batch_size)
    
    # Create model
    model = create_model(num_classes=len(class_names))
    model = model.to(device)
    
    # ✨ IMPROVEMENT 1: Weighted Loss Function
    # Weight NORMAL class 3x more to balance the 1:3 class imbalance
    print(f"\n⚖️  IMPROVEMENT 1: Weighted Loss Function")
    class_weights = torch.tensor([3.0, 1.0])  # [NORMAL, PNEUMONIA]
    print(f"   Class weights: NORMAL=3.0, PNEUMONIA=1.0")
    print(f"   → This balances the 1:3 class imbalance in training data")
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # ✨ IMPROVEMENT 2: Learning Rate Scheduler
    print(f"\n📉 IMPROVEMENT 2: Learning Rate Scheduler")
    print(f"   ReduceLROnPlateau: Reduces LR when validation loss plateaus")
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True
    )
    
    # ✨ IMPROVEMENT 3: Early Stopping
    print(f"\n⏹️  IMPROVEMENT 3: Early Stopping")
    print(f"   Patience: 5 epochs (stops if no improvement)")
    early_stopping = EarlyStopping(patience=5)
    
    # ✨ IMPROVEMENT 4: More Epochs
    print(f"\n⏱️  IMPROVEMENT 4: Extended Training")
    print(f"   Epochs: {num_epochs} (was 10)")
    print(f"   Expected time: {num_epochs * 2.5 / 10:.1f} minutes")
    
    # Training loop
    print(f"\n{'='*70}")
    print(f"🎯 Starting training...")
    print(f"{'='*70}\n")
    
    best_val_acc = 0.0
    best_balanced_acc = 0.0
    model_save_path = Path("models/resnet18_pneumonia_improved.pth")
    model_save_path.parent.mkdir(exist_ok=True)
    
    start_time = time.time()
    training_history = []
    
    for epoch in range(num_epochs):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"{'='*70}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc, val_class_accs = validate(model, val_loader, criterion, device, "Validation")
        
        # Calculate balanced accuracy (average of per-class accuracies)
        balanced_acc = (val_class_accs[0] + val_class_accs[1]) / 2
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"\n📊 Epoch {epoch+1} Summary:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        print(f"   Val NORMAL Acc:    {val_class_accs[0]:.2f}%")
        print(f"   Val PNEUMONIA Acc: {val_class_accs[1]:.2f}%")
        print(f"   Balanced Acc:      {balanced_acc:.2f}%")
        print(f"   Learning Rate:     {current_lr:.6f}")
        
        # Save if best balanced accuracy
        if balanced_acc > best_balanced_acc:
            best_balanced_acc = balanced_acc
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'balanced_acc': balanced_acc,
                'class_accs': val_class_accs,
                'class_names': class_names
            }, model_save_path)
            print(f"   ✓ Model saved! (Best Balanced Acc: {best_balanced_acc:.2f}%)")
        
        # Store history
        training_history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'balanced_acc': balanced_acc,
            'normal_acc': val_class_accs[0],
            'pneumonia_acc': val_class_accs[1]
        })
        
        # Early stopping check
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"\n⏹️  Early stopping triggered at epoch {epoch+1}")
            print(f"   No improvement for {early_stopping.patience} epochs")
            break
    
    training_time = time.time() - start_time
    
    # Final evaluation on test set
    print(f"\n{'='*70}")
    print(f"✓ Training completed in {training_time/60:.2f} minutes")
    print(f"✓ Best validation accuracy: {best_val_acc:.2f}%")
    print(f"✓ Best balanced accuracy: {best_balanced_acc:.2f}%")
    print(f"{'='*70}")
    
    print(f"\n📊 Evaluating on test set...")
    test_loss, test_acc, test_class_accs = validate(model, test_loader, criterion, device, "Testing")
    test_balanced_acc = (test_class_accs[0] + test_class_accs[1]) / 2
    
    print(f"\n{'='*70}")
    print(f"🎯 FINAL TEST RESULTS")
    print(f"{'='*70}")
    print(f"   Overall Accuracy:     {test_acc:.2f}%")
    print(f"   NORMAL Accuracy:      {test_class_accs[0]:.2f}%")
    print(f"   PNEUMONIA Accuracy:   {test_class_accs[1]:.2f}%")
    print(f"   Balanced Accuracy:    {test_balanced_acc:.2f}%")
    print(f"{'='*70}")
    
    print(f"\n✓ Improved model saved at: {model_save_path.absolute()}")
    
    # Save training history
    history_path = Path("models/training_history_improved.txt")
    with open(history_path, 'w') as f:
        f.write("Epoch,Train_Loss,Train_Acc,Val_Loss,Val_Acc,Balanced_Acc,Normal_Acc,Pneumonia_Acc\n")
        for h in training_history:
            f.write(f"{h['epoch']},{h['train_loss']:.4f},{h['train_acc']:.2f},"
                   f"{h['val_loss']:.4f},{h['val_acc']:.2f},{h['balanced_acc']:.2f},"
                   f"{h['normal_acc']:.2f},{h['pneumonia_acc']:.2f}\n")
    print(f"✓ Training history saved at: {history_path.absolute()}")
    
    print(f"\n{'='*70}")
    print(f"💡 IMPROVEMENTS vs ORIGINAL:")
    print(f"{'='*70}")
    print(f"   Original Overall Acc:     88.14%")
    print(f"   Original NORMAL Acc:      70.09%")
    print(f"   Original PNEUMONIA Acc:   98.97%")
    print(f"   Original Balanced Acc:    84.53%")
    print(f"")
    print(f"   Improved Overall Acc:     {test_acc:.2f}%  (Δ {test_acc-88.14:+.2f}%)")
    print(f"   Improved NORMAL Acc:      {test_class_accs[0]:.2f}%  (Δ {test_class_accs[0]-70.09:+.2f}%)")
    print(f"   Improved PNEUMONIA Acc:   {test_class_accs[1]:.2f}%  (Δ {test_class_accs[1]-98.97:+.2f}%)")
    print(f"   Improved Balanced Acc:    {test_balanced_acc:.2f}%  (Δ {test_balanced_acc-84.53:+.2f}%)")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    # Train with improved settings
    train_model(num_epochs=30, batch_size=32, learning_rate=0.001)
