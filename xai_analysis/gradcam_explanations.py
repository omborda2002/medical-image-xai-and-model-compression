"""
Step 3 (IMPROVED): Generate Grad-CAM Explanations using Improved Model

Uses the improved model trained with weighted loss and more epochs.
"""

import torch
import torch.nn.functional as F
from torchvision import transforms, models
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import random

def load_model():
    """Load the improved trained model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model architecture
    model = models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    
    # Load improved weights
    checkpoint = torch.load('models/resnet18_pneumonia.pth', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model = model.to(device)
    
    class_names = checkpoint['class_names']
    print(f"✓ Improved model loaded. Classes: {class_names}")
    return model, class_names, device

def load_and_preprocess_image(image_path):
    """Load and preprocess image for the model."""
    img = Image.open(image_path).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    transform_vis = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    
    input_tensor = transform(img).unsqueeze(0)
    rgb_img = transform_vis(img).permute(1, 2, 0).numpy()
    
    return input_tensor, rgb_img

def generate_gradcam(model, input_tensor, target_layer, device):
    """Generate Grad-CAM heatmap."""
    input_tensor = input_tensor.to(device)
    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=input_tensor, targets=None)
    grayscale_cam = grayscale_cam[0, :]
    return grayscale_cam

def visualize_and_save(original_img, gradcam_heatmap, image_path, prediction, class_names, save_dir):
    """Create and save visualization."""
    visualization = show_cam_on_image(original_img, gradcam_heatmap, use_rgb=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(original_img)
    axes[0].set_title('Original X-Ray', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(gradcam_heatmap, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    axes[2].imshow(visualization)
    pred_class = class_names[prediction]
    axes[2].set_title(f'Grad-CAM Overlay\nPrediction: {pred_class}', 
                     fontsize=12, fontweight='bold')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    save_path = save_dir / f"gradcam_{Path(image_path).stem}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: {save_path.name}")
    return save_path

def select_test_images(test_dir, num_images=5):
    """Select random test images from both classes."""
    normal_dir = test_dir / "NORMAL"
    pneumonia_dir = test_dir / "PNEUMONIA"
    
    normal_images = list(normal_dir.glob("*.jpeg"))
    pneumonia_images = list(pneumonia_dir.glob("*.jpeg"))
    
    selected_normal = random.sample(normal_images, min(2, len(normal_images)))
    selected_pneumonia = random.sample(pneumonia_images, min(3, len(pneumonia_images)))
    
    selected_images = selected_normal + selected_pneumonia
    random.shuffle(selected_images)
    
    return selected_images[:num_images]

def main():
    """Generate Grad-CAM explanations for test images."""
    print("="*60)
    print("Grad-CAM Explanation Generation (IMPROVED MODEL)")
    print("="*60)
    
    save_dir = Path("results/visualizations")
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n📦 Loading improved model...")
    model, class_names, device = load_model()
    
    target_layer = model.layer4[-1]
    
    print("\n🖼️  Selecting test images...")
    test_dir = Path("data/chest_xray/test")
    test_images = select_test_images(test_dir, num_images=5)
    
    print(f"✓ Selected {len(test_images)} test images")
    
    print("\n🔥 Generating Grad-CAM explanations...")
    results = []
    
    for i, img_path in enumerate(test_images, 1):
        print(f"\n[{i}/{len(test_images)}] Processing: {img_path.name}")
        
        input_tensor, rgb_img = load_and_preprocess_image(img_path)
        
        model.eval()
        with torch.no_grad():
            output = model(input_tensor.to(device))
            prediction = output.argmax(dim=1).item()
            confidence = F.softmax(output, dim=1)[0][prediction].item()
        
        true_label = "NORMAL" if "NORMAL" in str(img_path) else "PNEUMONIA"
        pred_label = class_names[prediction]
        
        print(f"  True: {true_label} | Predicted: {pred_label} (confidence: {confidence:.2%})")
        
        gradcam_heatmap = generate_gradcam(model, input_tensor, target_layer, device)
        
        save_path = visualize_and_save(rgb_img, gradcam_heatmap, img_path, 
                                       prediction, class_names, save_dir)
        
        results.append({
            'image': img_path.name,
            'true_label': true_label,
            'predicted': pred_label,
            'confidence': confidence,
            'visualization': save_path
        })
    
    print("\n" + "="*60)
    print("✓ Grad-CAM explanations generated successfully!")
    print(f"✓ Visualizations saved in: {save_dir.absolute()}")
    print("="*60)
    
    print("\n📊 Summary:")
    for r in results:
        status = "✓" if r['true_label'] == r['predicted'] else "✗"
        print(f"  {status} {r['image']}: {r['predicted']} ({r['confidence']:.1%})")

if __name__ == "__main__":
    random.seed(42)
    main()
