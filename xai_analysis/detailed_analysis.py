"""
Step 6: Detailed Model Analysis and Evaluation

This script provides in-depth analysis of model performance:
- Test set evaluation with confusion matrix
- Per-class accuracy analysis
- Confidence distribution analysis
- Recommendations for improvement
"""

import torch
import torch.nn.functional as F
from torchvision import transforms, models, datasets
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from pathlib import Path
from tqdm import tqdm

def load_model():
    """Load the improved trained model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    checkpoint = torch.load('models/resnet18_pneumonia.pth', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model = model.to(device)
    class_names = checkpoint['class_names']
    print(f"✓ Improved model loaded")
    return model, class_names, device

def get_test_loader(batch_size=32):
    """Load test dataset."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_dataset = datasets.ImageFolder('data/chest_xray/test', transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    return test_loader, test_dataset.classes

def evaluate_model(model, loader, device):
    """Comprehensive evaluation on test set."""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    correct_by_class = {0: 0, 1: 0}
    total_by_class = {0: 0, 1: 0}
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc="Evaluating"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            # Per-class accuracy
            for label, pred in zip(labels.cpu().numpy(), predicted.cpu().numpy()):
                total_by_class[label] += 1
                if label == pred:
                    correct_by_class[label] += 1
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs), correct_by_class, total_by_class

def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Test Set', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    
    # Add percentages
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            percentage = cm[i, j] / cm[i].sum() * 100
            plt.text(j+0.5, i+0.7, f'({percentage:.1f}%)', 
                    ha='center', va='center', fontsize=10, color='red')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Confusion matrix saved: {save_path}")

def plot_confidence_distribution(y_true, y_probs, class_names, save_path):
    """Plot confidence distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Get confidence (max probability) for each prediction
    confidences = np.max(y_probs, axis=1)
    predicted_classes = np.argmax(y_probs, axis=1)
    
    # Separate correct and incorrect predictions
    correct_mask = (y_true == predicted_classes)
    correct_conf = confidences[correct_mask]
    incorrect_conf = confidences[~correct_mask]
    
    # Plot 1: Confidence distribution
    axes[0].hist(correct_conf, bins=30, alpha=0.7, label=f'Correct (n={len(correct_conf)})', color='green')
    axes[0].hist(incorrect_conf, bins=30, alpha=0.7, label=f'Incorrect (n={len(incorrect_conf)})', color='red')
    axes[0].axvline(x=0.5, color='black', linestyle='--', label='Threshold=0.5')
    axes[0].set_xlabel('Confidence (Max Probability)', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Confidence Distribution', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Plot 2: Per-class confidence
    for i, class_name in enumerate(class_names):
        class_mask = y_true == i
        class_conf = confidences[class_mask]
        axes[1].hist(class_conf, bins=30, alpha=0.6, label=f'{class_name} (n={len(class_conf)})')
    
    axes[1].set_xlabel('Confidence', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Confidence by True Class', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Confidence distribution saved: {save_path}")

def plot_roc_curve(y_true, y_probs, class_names, save_path):
    """Plot ROC curve."""
    plt.figure(figsize=(10, 8))
    
    # For binary classification
    fpr, tpr, thresholds = roc_curve(y_true, y_probs[:, 1])
    roc_auc = auc(fpr, tpr)
    
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - Pneumonia Detection', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ ROC curve saved: {save_path}")
    
    return roc_auc

def analyze_errors(model, loader, device, class_names, num_errors=10):
    """Find and analyze misclassified examples."""
    model.eval()
    errors = []
    
    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(loader):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            # Find errors in this batch
            error_mask = (predicted != labels)
            if error_mask.any():
                for i in range(len(labels)):
                    if error_mask[i]:
                        errors.append({
                            'true_label': class_names[labels[i].item()],
                            'predicted': class_names[predicted[i].item()],
                            'confidence': probs[i][predicted[i]].item(),
                            'true_prob': probs[i][labels[i]].item()
                        })
                        
                        if len(errors) >= num_errors:
                            break
            
            if len(errors) >= num_errors:
                break
    
    return errors

def main():
    """Main analysis function."""
    print("="*70)
    print("DETAILED MODEL ANALYSIS")
    print("="*70)
    
    # Setup
    results_dir = Path("results/analysis")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print("\n📦 Loading model...")
    model, class_names, device = load_model()
    print(f"✓ Model loaded. Classes: {class_names}")
    print(f"✓ Device: {device}")
    
    # Load test data
    print("\n📊 Loading test dataset...")
    test_loader, _ = get_test_loader(batch_size=32)
    print(f"✓ Test loader ready")
    
    # Evaluate
    print("\n🔍 Evaluating on full test set...")
    y_pred, y_true, y_probs, correct_by_class, total_by_class = evaluate_model(model, test_loader, device)
    
    # Calculate metrics
    overall_accuracy = np.mean(y_pred == y_true)
    normal_accuracy = correct_by_class[0] / total_by_class[0]
    pneumonia_accuracy = correct_by_class[1] / total_by_class[1]
    
    print(f"\n{'='*70}")
    print("RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"\n📊 Overall Metrics:")
    print(f"   Total Test Samples: {len(y_true)}")
    print(f"   Overall Accuracy: {overall_accuracy*100:.2f}%")
    print(f"\n📈 Per-Class Performance:")
    print(f"   NORMAL Accuracy:    {normal_accuracy*100:.2f}% ({correct_by_class[0]}/{total_by_class[0]} correct)")
    print(f"   PNEUMONIA Accuracy: {pneumonia_accuracy*100:.2f}% ({correct_by_class[1]}/{total_by_class[1]} correct)")
    
    # Classification report
    print(f"\n📋 Detailed Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))
    
    # Generate visualizations
    print(f"\n🎨 Generating analysis visualizations...")
    
    # 1. Confusion Matrix
    plot_confusion_matrix(y_true, y_pred, class_names, 
                         results_dir / "confusion_matrix.png")
    
    # 2. Confidence Distribution
    plot_confidence_distribution(y_true, y_probs, class_names,
                                results_dir / "confidence_distribution.png")
    
    # 3. ROC Curve
    roc_auc = plot_roc_curve(y_true, y_probs, class_names,
                            results_dir / "roc_curve.png")
    print(f"\n📊 ROC AUC Score: {roc_auc:.3f}")
    
    # Analyze errors
    print(f"\n❌ Analyzing misclassified examples...")
    errors = analyze_errors(model, test_loader, device, class_names, num_errors=10)
    print(f"\nTop 10 Misclassified Examples:")
    print(f"{'True Label':<15} {'Predicted':<15} {'Confidence':<12} {'True Prob':<12}")
    print("-" * 60)
    for err in errors:
        print(f"{err['true_label']:<15} {err['predicted']:<15} {err['confidence']:<12.3f} {err['true_prob']:<12.3f}")
    
    # RECOMMENDATIONS
    print(f"\n{'='*70}")
    print("🔧 RECOMMENDATIONS FOR IMPROVEMENT")
    print(f"{'='*70}")
    
    print("\n📊 Current Status Analysis:")
    if overall_accuracy >= 0.90:
        print("   ✅ Model performance is EXCELLENT (≥90%)")
    elif overall_accuracy >= 0.80:
        print("   ⚠️  Model performance is GOOD but can be improved (80-90%)")
    else:
        print("   ❌ Model performance needs significant improvement (<80%)")
    
    # Check class imbalance impact
    acc_diff = abs(normal_accuracy - pneumonia_accuracy)
    if acc_diff > 0.1:
        print(f"   ⚠️  Class imbalance detected: {acc_diff*100:.1f}% accuracy difference")
    
    # Confidence analysis
    low_confidence_mask = np.max(y_probs, axis=1) < 0.8
    low_conf_percentage = np.mean(low_confidence_mask) * 100
    print(f"   ℹ️  {low_conf_percentage:.1f}% predictions have confidence <80%")
    
    print("\n🎯 Recommended Actions:")
    
    if overall_accuracy < 0.85:
        print("\n   1. 🔄 INCREASE TRAINING EPOCHS:")
        print("      • Current: 10 epochs")
        print("      • Recommended: 20-30 epochs")
        print("      • Why: Model may not have fully converged")
    
    if acc_diff > 0.1:
        print("\n   2. ⚖️  ADDRESS CLASS IMBALANCE:")
        print("      • Use weighted loss function")
        print("      • Apply class weights in training")
        print("      • Use data augmentation more aggressively")
    
    if low_conf_percentage > 20:
        print("\n   3. 💪 IMPROVE MODEL CAPACITY:")
        print("      • Try ResNet34 or ResNet50")
        print("      • Use ensemble of models")
        print("      • Apply better data augmentation")
    
    print("\n   4. 🔍 GENERAL IMPROVEMENTS:")
    print("      • Use stratified k-fold cross-validation")
    print("      • Implement early stopping")
    print("      • Try different learning rates")
    print("      • Use learning rate scheduling")
    print("      • Apply test-time augmentation")
    
    print(f"\n{'='*70}")
    print(f"✓ Analysis complete! Results saved in: {results_dir.absolute()}")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()
