"""
Step 4 (IMPROVED): Generate LIME Explanations using Improved Model
"""

import torch
import torch.nn.functional as F
from torchvision import transforms, models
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
    print(f"✓ Improved model loaded. Classes: {class_names}")
    return model, class_names, device

def get_prediction_function(model, device):
    """Create prediction function for LIME."""
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    def predict_fn(images):
        batch = torch.stack([transform(Image.fromarray(img.astype('uint8'))) for img in images])
        batch = batch.to(device)
        
        model.eval()
        with torch.no_grad():
            outputs = model(batch)
            probs = F.softmax(outputs, dim=1)
        
        return probs.cpu().numpy()
    
    return predict_fn

def load_and_preprocess_image(image_path):
    """Load image for LIME."""
    img = Image.open(image_path).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img)
    return img_array

def generate_lime_explanation(image, predict_fn, num_samples=1000):
    """Generate LIME explanation."""
    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        image,
        predict_fn,
        top_labels=2,
        hide_color=0,
        num_samples=num_samples
    )
    return explanation

def visualize_and_save(original_img, explanation, predicted_class, image_path, class_names, save_dir):
    """Create and save LIME visualization."""
    
    temp, mask = explanation.get_image_and_mask(
        predicted_class,
        positive_only=True,
        num_features=10,
        hide_rest=False
    )
    
    temp_all, mask_all = explanation.get_image_and_mask(
        predicted_class,
        positive_only=False,
        num_features=10,
        hide_rest=False
    )
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(original_img)
    axes[0].set_title('Original X-Ray', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(mark_boundaries(temp, mask))
    axes[1].set_title('LIME: Positive Features\n(Green = supports prediction)', 
                     fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    axes[2].imshow(mark_boundaries(temp_all, mask_all))
    pred_label = class_names[predicted_class]
    axes[2].set_title(f'LIME: All Features\nPrediction: {pred_label}', 
                     fontsize=12, fontweight='bold')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    save_path = save_dir / f"lime_{Path(image_path).stem}.png"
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
    """Generate LIME explanations for test images."""
    print("="*60)
    print("LIME Explanation Generation (IMPROVED MODEL)")
    print("="*60)
    
    save_dir = Path("results/visualizations")
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n📦 Loading improved model...")
    model, class_names, device = load_model()
    predict_fn = get_prediction_function(model, device)
    
    print("\n🖼️  Selecting test images...")
    test_dir = Path("data/chest_xray/test")
    test_images = select_test_images(test_dir, num_images=5)
    
    print(f"✓ Selected {len(test_images)} test images")
    
    print("\n🔬 Generating LIME explanations...")
    print("(This may take a few minutes...)")
    results = []
    
    for i, img_path in enumerate(test_images, 1):
        print(f"\n[{i}/{len(test_images)}] Processing: {img_path.name}")
        
        img_array = load_and_preprocess_image(img_path)
        
        probs = predict_fn([img_array])[0]
        prediction = np.argmax(probs)
        confidence = probs[prediction]
        
        true_label = "NORMAL" if "NORMAL" in str(img_path) else "PNEUMONIA"
        pred_label = class_names[prediction]
        
        print(f"  True: {true_label} | Predicted: {pred_label} (confidence: {confidence:.2%})")
        print(f"  Generating LIME explanation (sampling 1000 instances)...")
        
        explanation = generate_lime_explanation(img_array, predict_fn, num_samples=1000)
        
        save_path = visualize_and_save(img_array, explanation, prediction, 
                                       img_path, class_names, save_dir)
        
        results.append({
            'image': img_path.name,
            'true_label': true_label,
            'predicted': pred_label,
            'confidence': confidence,
            'visualization': save_path
        })
    
    print("\n" + "="*60)
    print("✓ LIME explanations generated successfully!")
    print(f"✓ Visualizations saved in: {save_dir.absolute()}")
    print("="*60)
    
    print("\n📊 Summary:")
    for r in results:
        status = "✓" if r['true_label'] == r['predicted'] else "✗"
        print(f"  {status} {r['image']}: {r['predicted']} ({r['confidence']:.1%})")

if __name__ == "__main__":
    random.seed(42)
    main()
