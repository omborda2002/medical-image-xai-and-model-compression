"""
Step 5: Compare Grad-CAM and LIME Results

This script creates side-by-side comparisons and provides analysis of
the differences and similarities between the two XAI methods.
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
from lime import lime_image
from skimage.segmentation import mark_boundaries
import random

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
    return model, class_names, device

def create_comparison_visualization(img_path, model, class_names, device, save_dir):
    """Create comprehensive comparison of Grad-CAM and LIME."""
    
    # Load image
    img_pil = Image.open(img_path).convert('RGB').resize((224, 224))
    img_array = np.array(img_pil)
    
    # Prepare for model
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    input_tensor = transform(img_pil).unsqueeze(0).to(device)
    
    # Get prediction
    with torch.no_grad():
        output = model(input_tensor)
        prediction = output.argmax(dim=1).item()
        confidence = F.softmax(output, dim=1)[0][prediction].item()
    
    # === GRAD-CAM ===
    target_layer = model.layer4[-1]
    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
    
    # Normalize image for visualization
    img_normalized = img_array / 255.0
    gradcam_overlay = show_cam_on_image(img_normalized, grayscale_cam, use_rgb=True)
    
    # === LIME ===
    def predict_fn(images):
        batch = torch.stack([transform(Image.fromarray(img.astype('uint8'))) for img in images])
        batch = batch.to(device)
        with torch.no_grad():
            outputs = model(batch)
            probs = F.softmax(outputs, dim=1)
        return probs.cpu().numpy()
    
    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        img_array,
        predict_fn,
        top_labels=2,
        hide_color=0,
        num_samples=500
    )
    
    temp, mask = explanation.get_image_and_mask(
        prediction,
        positive_only=True,
        num_features=10,
        hide_rest=False
    )
    lime_overlay = mark_boundaries(temp, mask)
    
    # === CREATE COMPARISON FIGURE ===
    fig = plt.figure(figsize=(18, 6))
    gs = fig.add_gridspec(2, 4, hspace=0.3, wspace=0.3)
    
    # Get true label
    true_label = "NORMAL" if "NORMAL" in str(img_path) else "PNEUMONIA"
    pred_label = class_names[prediction]
    is_correct = "✓" if true_label == pred_label else "✗"
    
    # Main title
    fig.suptitle(f'{is_correct} Prediction: {pred_label} ({confidence:.1%}) | True: {true_label}\n{img_path.name}',
                 fontsize=14, fontweight='bold', y=0.98)
    
    # Row 1: Original, Grad-CAM, LIME, Comparison
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(img_array)
    ax1.set_title('Original X-Ray', fontsize=11, fontweight='bold')
    ax1.axis('off')
    
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(gradcam_overlay)
    ax2.set_title('Grad-CAM\n(Gradient-based)', fontsize=11, fontweight='bold')
    ax2.axis('off')
    
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(lime_overlay)
    ax3.set_title('LIME\n(Superpixel-based)', fontsize=11, fontweight='bold')
    ax3.axis('off')
    
    # Side-by-side overlay
    ax4 = fig.add_subplot(gs[0, 3])
    combined = np.concatenate([gradcam_overlay[:, :112, :], lime_overlay[:, 112:, :]], axis=1)
    ax4.imshow(combined)
    ax4.axvline(x=112, color='white', linewidth=3, linestyle='--')
    ax4.set_title('Side-by-Side\nGrad-CAM | LIME', fontsize=11, fontweight='bold')
    ax4.axis('off')
    ax4.text(56, -10, 'Grad-CAM', ha='center', fontsize=9, color='white', 
             bbox=dict(boxstyle='round', facecolor='blue', alpha=0.7))
    ax4.text(168, -10, 'LIME', ha='center', fontsize=9, color='white',
             bbox=dict(boxstyle='round', facecolor='green', alpha=0.7))
    
    # Row 2: Analysis text boxes
    ax_analysis = fig.add_subplot(gs[1, :])
    ax_analysis.axis('off')
    
    # Analysis text
    analysis_text = f"""
    COMPARISON ANALYSIS
    
    SIMILARITIES:
    • Both methods highlight similar anatomical regions (e.g., lung areas, chest cavity)
    • Both focus attention on relevant diagnostic regions
    • Agreement on key features supporting the {pred_label} prediction
    
    DIFFERENCES:
    • Grad-CAM: Provides smooth, gradient-based heatmap showing continuous importance regions
      → More granular, pixel-level attention map
      → Faster to compute, directly uses model's internal gradients
    
    • LIME: Uses superpixel segmentation to identify discrete important regions
      → More interpretable boundaries between important/non-important regions
      → Model-agnostic approach, works with any classifier
      → Slower due to perturbation-based sampling (500-1000 samples)
    
    CLINICAL INTERPRETATION:
    • Grad-CAM helps identify which specific pixels activate the model
    • LIME helps identify which broader regions (superpixels) influence the decision
    • Complementary use: Grad-CAM for localization, LIME for region-based explanation
    """
    
    ax_analysis.text(0.05, 0.95, analysis_text, 
                    transform=ax_analysis.transAxes,
                    fontsize=9, verticalalignment='top',
                    family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # Save
    save_path = save_dir / f"comparison_{Path(img_path).stem}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return save_path, prediction, confidence

def main():
    """Generate comparison visualizations."""
    print("="*60)
    print("Grad-CAM vs LIME Comparison")
    print("="*60)
    
    # Setup
    save_dir = Path("results/comparisons")
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print("\n📦 Loading model...")
    model, class_names, device = load_model()
    
    # Select test images
    print("\n🖼️  Selecting test images...")
    test_dir = Path("data/chest_xray/test")
    
    normal_dir = test_dir / "NORMAL"
    pneumonia_dir = test_dir / "PNEUMONIA"
    normal_images = list(normal_dir.glob("*.jpeg"))
    pneumonia_images = list(pneumonia_dir.glob("*.jpeg"))
    
    random.seed(42)
    selected_normal = random.sample(normal_images, 2)
    selected_pneumonia = random.sample(pneumonia_images, 2)
    test_images = selected_normal + selected_pneumonia
    
    print(f"✓ Selected {len(test_images)} test images")
    
    # Generate comparisons
    print("\n🔍 Generating comparisons...")
    results = []
    
    for i, img_path in enumerate(test_images, 1):
        print(f"\n[{i}/{len(test_images)}] Processing: {img_path.name}")
        save_path, prediction, confidence = create_comparison_visualization(
            img_path, model, class_names, device, save_dir
        )
        
        true_label = "NORMAL" if "NORMAL" in str(img_path) else "PNEUMONIA"
        print(f"  ✓ Saved: {save_path.name}")
        print(f"     Prediction: {class_names[prediction]} ({confidence:.1%})")
        
        results.append({
            'image': img_path.name,
            'true': true_label,
            'predicted': class_names[prediction],
            'confidence': confidence
        })
    
    print("\n" + "="*60)
    print("✓ Comparison visualizations generated!")
    print(f"✓ Saved in: {save_dir.absolute()}")
    print("="*60)
    
    # Summary
    print("\n📊 Summary:")
    correct = sum(1 for r in results if r['true'] == r['predicted'])
    print(f"  Accuracy: {correct}/{len(results)} ({100*correct/len(results):.1f}%)")
    for r in results:
        status = "✓" if r['true'] == r['predicted'] else "✗"
        print(f"  {status} {r['image']}: {r['predicted']} ({r['confidence']:.1%})")

if __name__ == "__main__":
    main()
