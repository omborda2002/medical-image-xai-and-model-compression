import os
import time
import numpy as np
import pandas as pd

from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import matplotlib.lines as mlines
from matplotlib.patches import Patch


import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

import torch_pruning as tp
import json
import os
import random
from pathlib import Path
from PIL import Image
import numpy as np


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models

# ---------- CONFIG ----------
DATA_DIR = "./mvtec_balanced_advanced" 
BATCH_SIZE = 32
IMG_SIZE = 224
DEVICE = "cpu"
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Training / pruning hyperparams
LR = 1e-4
BASE_EPOCHS = 30
PATIENCE = 5
TOTAL_PRUNE = 0.40            # 40% channels total (budget)
ONE_SHOT_FINE_TUNE_EPOCHS = 5
ITER_STEPS = 4                # number of iterative rounds
ITER_PRUNE_PER_STEP = TOTAL_PRUNE / ITER_STEPS
ITER_FINE_TUNE_EPOCHS = 2     # fine-tune after each iterative step

LATENCY_RUNS = 100
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

class MVTECBinaryDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root = Path(root_dir)
        self.transform = transform
        self.samples = []
        for p in (self.root / 'good').glob('*.png'):
            self.samples.append((p, 0))
        for p in (self.root / 'anomaly').glob('*.png'):
            self.samples.append((p, 1))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        p, lbl = self.samples[idx]
        img = Image.open(p).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, lbl


def get_loaders():
    transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7,1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2,0.2,0.2,0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    dataset = MVTECBinaryDataset(DATA_DIR, transform=transform)
    n = len(dataset)
    train_n = int(0.8 * n)
    val_n = n - train_n
    ds_train, ds_val = random_split(dataset, [train_n, val_n])
    train_loader = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(ds_val, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    return train_loader, val_loader


def model_size_mb(model):
    torch.save(model.state_dict(), "tmp_prune.pth")
    size_mb = os.path.getsize("tmp_prune.pth") / (1024*1024)
    os.remove("tmp_prune.pth")
    return size_mb

def measure_latency_ms(model, runs=LATENCY_RUNS):
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
    # warmup
    for _ in range(10):
        _ = model(dummy)
    times = []
    with torch.no_grad():
        for _ in range(runs):
            t0 = time.time()
            _ = model(dummy)
            t1 = time.time()
            times.append((t1 - t0) * 1000)
    return float(np.mean(times))

def calculate_sparsity(model):
    total_params = sum(p.numel() for p in models.mobilenet_v2().parameters())
    remaining = sum(p.numel() for p in model.parameters())
    sparsity = 1 - remaining / total_params
    return sparsity


def evaluate_binary(model, loader, plot_cm=False, print_report=True, cm_name='ConfusionMatrix'):
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            p = out.argmax(1)
            preds.extend(p.cpu().numpy())
            gts.extend(y.cpu().numpy())
    if print_report:
        print(classification_report(gts, preds, target_names=["good","defective"]))
    if plot_cm:
        cm = confusion_matrix(gts, preds)
        plt.figure(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=["good","defective"],
                    yticklabels=["good","defective"], cmap="Blues")
        plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix")
        plt.savefig(f"results/{cm_name}.png")
        

    accuracy = accuracy_score(gts, preds)
    precision = precision_score(gts, preds, zero_division=0)
    recall = recall_score(gts, preds, zero_division=0)
    f1 = f1_score(gts, preds, zero_division=0)

    return accuracy, precision, recall, f1


def build_model():  
    net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    net.classifier[1] = nn.Linear(net.last_channel, 2)
    return net


def train_with_earlystopping(model, train_loader, val_loader, epochs=BASE_EPOCHS, patience=PATIENCE, lr=LR):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val = 0.0
    counter = 0
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for x, y in tqdm(train_loader, desc=f"Train epoch {epoch+1}/{epochs}"):
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        val_accuracy, val_precision, val_recall, val_f1 = evaluate_binary(model, val_loader, plot_cm=False, print_report=False)
        print(f"Epoch {epoch+1} val_acc={val_accuracy:.4f}")
        if val_accuracy > best_val:
            best_val = val_accuracy
            counter = 0
            torch.save(model.state_dict(), "models/baseline_best.pth")
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping")
                break
    model.load_state_dict(torch.load("models/baseline_best.pth"))
    return model

def one_shot_prune_and_finetune(base_model, importance_obj, prune_ratio=TOTAL_PRUNE,
                                fine_tune_epochs=ONE_SHOT_FINE_TUNE_EPOCHS):
    # copy model to avoid destroying baseline (optional)
    model = base_model  # we will prune in-place from current model (already trained baseline)
    model = model.to(DEVICE)

    example_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
    pruner = tp.pruner.MagnitudePruner(  # we'll use MagnitudePruner but pass importance
        model,
        example_inputs=example_input,
        importance=importance_obj,
        global_pruning=True,
        ch_sparsity=prune_ratio
    )
    with torch.no_grad():
        pruner.step()
    # pruner.step()  # one-shot

    # fine-tune
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    for epoch in range(fine_tune_epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
    return model

def iterative_prune_and_finetune(base_model, importance_obj, total_prune=TOTAL_PRUNE,
                                 steps=ITER_STEPS, prune_per_step=None,
                                 fine_tune_epochs=ITER_FINE_TUNE_EPOCHS,
                                 activation_batches=20):
    """
    Iterative pruning + fine-tuning supporting:
        - MagnitudeImportance
        - ActivationImportance
        - ComputeMatGrad
    """
    model = base_model.to(DEVICE)
    example_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)

    if prune_per_step is None:
        prune_per_step = total_prune / steps

    for step in range(steps):
        print(f"\n=== PRUNING STEP {step+1}/{steps} ===")

        # -----------------------------
        # 1. ActivationImportance → collect activations
        # -----------------------------
        if isinstance(importance_obj, tp.importance.ActivationImportance):
            print("Collecting activation statistics for ActivationImportance...")
            model.eval()
            with torch.no_grad():
                for i, (x, _) in enumerate(train_loader):
                    x = x.to(DEVICE)
                    _ = model(x)
                    importance_obj(model, x)  # computes importance per batch
                    if i >= activation_batches:
                        break
            print("Activation stats collected!")

        # -----------------------------
        # 2. ComputeMatGrad → run forward + backward to get gradients
        # -----------------------------
        elif isinstance(importance_obj, tp.importance.ComputeMatGrad):
            print("Computing gradients for ComputeMatGrad...")
            model.train()
            x, y = next(iter(train_loader))
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer = torch.optim.Adam(model.parameters(), lr=LR)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            print("Gradients computed!")

        # -----------------------------
        # 3. MagnitudeImportance → no prep needed
        # -----------------------------
        else:
            print("Using MagnitudeImportance (no preprocessing required).")

        # -----------------------------
        # 4. Prune
        # -----------------------------
        pruner = tp.pruner.MagnitudePruner(
            model,
            example_inputs=example_input,
            importance=importance_obj,
            global_pruning=True,
            ch_sparsity=prune_per_step,
            ignored_layers=[model.classifier[1]]  # protect final classifier
        )
        pruner.step()
        print("Pruning step completed.")

        # -----------------------------
        # 5. Fine-tune
        # -----------------------------
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        for e in range(fine_tune_epochs):
            model.train()
            total_loss = 0.0
            for x, y in train_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f" Fine-tune epoch {e+1}/{fine_tune_epochs} | loss={total_loss:.4f}")

    return model

def generate_plots(results):
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['legend.fontsize'] = 10
    # Collect data including baseline
    labels = ['Baseline']
    size = [results['baseline']['size']]
    latency = [results['baseline']['lat']]

    for approach in ['one_shot', 'iterative']:
        for method in ['magnitude', 'hessian']:
            entry = results[approach][method]
            labels.append(f"{method.capitalize()} ({approach.replace('_',' ').capitalize()})")
            size.append(entry["size"])
            latency.append(entry["lat"])

    x = np.arange(len(labels))
    width = 0.35  # bar width

    fig, ax1 = plt.subplots(figsize=(15, 8))

    # Plot Size bars (left axis)
    bars1 = ax1.bar(x - width/2, size, width, color='#3498db', label='Size (MB)')
    ax1.set_ylabel("Size (MB)", fontweight='bold', color='#3498db')
    ax1.tick_params(axis='y', labelcolor='#3498db')

    # Plot Latency bars (right axis)
    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, latency, width, color='#e74c3c', label='Latency (ms)')
    ax2.set_ylabel("Latency (ms)", fontweight='bold', color='#e74c3c')
    ax2.tick_params(axis='y', labelcolor='#e74c3c')

    # X-axis labels
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=0, ha='center')

    # Title
    plt.title("Baseline vs Pruned Models: Size and Latency", fontweight='bold')

    # Combined legend
    legend_elements = [
        Patch(facecolor='#3498db', label='Size (MB)'),
        Patch(facecolor='#e74c3c', label='Latency (ms)')
    ]
    ax1.legend(handles=legend_elements, loc='upper right')

    # Annotate bars with values
    for bar, val in zip(bars1, size):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 0.1, f"{val:.2f}", ha='center', va='bottom', fontsize=10)
    for bar, val in zip(bars2, latency):
        ax2.text(bar.get_x() + bar.get_width()/2, val + 0.1, f"{val:.2f}", ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig('results/size_latency.png')
    plt.show()


    labels = ['Baseline']
    metrics = ['accuracy', 'precision', 'recall', 'f1']

    data = {
        'accuracy': [results['baseline']['accuracy']],
        'precision': [results['baseline']['precision']],
        'recall': [results['baseline']['recall']],
        'f1': [results['baseline']['f1']]
    }

    for approach in ['one_shot', 'iterative']:
        for method in ['magnitude', 'hessian']:
            entry = results[approach][method]
            labels.append(f"{method.capitalize()} ({approach.replace('_',' ').capitalize()})")
            for m in metrics:
                data[m].append(entry[m])

    # Convert metrics to percentages
    for m in metrics:
        data[m] = [v * 100 for v in data[m]]

    x = np.arange(len(labels))
    width = 0.2  # width of each bar

    fig, ax = plt.subplots(figsize=(14, 7))

    # Plot each metric
    bars_accuracy = ax.bar(x - 1.5*width, data['accuracy'], width, label='Accuracy', color='#3498db')
    bars_precision = ax.bar(x - 0.5*width, data['precision'], width, label='Precision', color='#2ecc71')
    bars_recall = ax.bar(x + 0.5*width, data['recall'], width, label='Recall', color='#e74c3c')
    bars_f1 = ax.bar(x + 1.5*width, data['f1'], width, label='F1 Score', color='#9b59b6')

    # Labels and title
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percentage (%)", fontweight='bold')
    ax.set_ylim(0, 105)
    ax.set_title("Performance Metrics Comparison Across Models", fontweight='bold')

    # Add value labels on top of bars
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + 1, f"{height:.1f}", ha='center', va='bottom', fontsize=10)

    for bars in [bars_accuracy, bars_precision, bars_recall, bars_f1]:
        add_labels(bars)

    # Move legend outside
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), borderaxespad=0., fontsize=11)

    plt.tight_layout()
    plt.savefig('results/performance_comparison.png')
    plt.show()


    entries = []

    # Baseline model
    entries.append({
        "label": "Baseline",
        "sparsity": results["baseline"]["sparsity"] * 100,
        "accuracy": results["baseline"]["accuracy"] * 100,
        "size": results["baseline"]["size"],
        "latency": results["baseline"]["lat"],
        "method": "baseline"
    })

    # Pruned models
    for approach in ["one_shot", "iterative"]:
        for method in ["magnitude", "hessian"]:
            d = results[approach][method]
            entries.append({
                "label": f"{method.capitalize()} ({approach.replace('_',' ').capitalize()})",
                "sparsity": d["sparsity"] * 100,
                "accuracy": d["accuracy"] * 100,
                "size": d["size"],
                "latency": d["lat"],
                "method": method,
                "approach": approach
            })

    # Convert to arrays
    labels = [e["label"] for e in entries]
    sparsity = np.array([e["sparsity"] for e in entries])
    accuracy = np.array([e["accuracy"] for e in entries])
    sizes = np.array([e["size"] for e in entries])
    latencies = np.array([e["latency"] for e in entries])
    methods = [e["method"] for e in entries]

    # Normalize bubble sizes
    bubble_size = (sizes - sizes.min()) / (sizes.max() - sizes.min() + 1e-9)
    bubble_size = 300 * (0.3 + bubble_size)  # scale nicely

    # Choose distinct colors for latency using a continuous colormap
    cmap = plt.cm.viridis

    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        sparsity,
        accuracy,
        s=bubble_size,
        c=latencies,
        cmap=cmap,
        alpha=0.85,
        edgecolor="black",
        linewidth=1.2
    )

    # Labels for each point
    for i, txt in enumerate(labels):
        plt.annotate(txt, (sparsity[i] + 0.8, accuracy[i] + 0.5), fontsize=10)

    # Colorbar for latency
    cbar = plt.colorbar(scatter, orientation="horizontal", pad=0.1)
    cbar.set_label("Latency (ms)", weight="bold")



    size_legend_values = [sizes.min(), sizes.mean(), sizes.max()]
    size_legend_bubbles = 300 * (0.3 + (np.array(size_legend_values) - sizes.min()) / (sizes.max() - sizes.min() + 1e-9))

    # Create invisible scatter points for legend
    for s, val in zip(size_legend_bubbles, size_legend_values):
        plt.scatter([], [], s=s, color="gray", alpha=0.6, edgecolor="black", linewidth=1.2,
                    label=f"Size: {val:.2f}")

    # Place legend outside the plot
    plt.legend(scatterpoints=1, frameon=True, labelspacing=1.2, title="Model Size \n      (MB)",
            bbox_to_anchor=(1, 0.93), loc="upper left")
    plt.title("Sparsity, Size, and Latency vs Accuracy", fontsize=18, fontweight="bold")
    plt.xlabel("Sparsity (%)", fontsize=14)
    plt.ylabel("Accuracy (%)", fontsize=14)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/scatterplot.png')
    plt.show()




if __name__ == "__main__":
    train_loader, val_loader = get_loaders()

    model = build_model().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    model = train_with_earlystopping(model, train_loader, val_loader, epochs=BASE_EPOCHS)
    baseline_accuracy, baseline_precision, baseline_recall, baseline_f1 = evaluate_binary(model, val_loader, plot_cm=True, cm_name='baseline_cm')
    baseline_latency = measure_latency_ms(model)
    baseline_size = model_size_mb(model)
    baseline_sparisty = calculate_sparsity(model)
    print("Baseline | recall:", baseline_recall, "lat(ms):", baseline_latency, "size(MB):", baseline_size, "sparsity: ", baseline_sparisty)

    # Heuristics to test
    heuristics = {
        "magnitude": tp.importance.MagnitudeImportance(p=2),
        "hessian": tp.importance.HessianImportance()   
    }


    results = {
        "baseline": {"accuracy": baseline_accuracy, "precision": baseline_precision, 
                    "recall": baseline_recall, "f1": baseline_f1, "lat": baseline_latency, "size": baseline_size, "sparsity": baseline_sparisty},
        # store per-heuristic & method
        "one_shot": {},
        "iterative": {}
    }

    # We'll perform pruning from a fresh copy of the baseline model each time.
    # Reload baseline model state dict each run to get same starting point.
    baseline_state = torch.load("models/baseline_best.pth", map_location=DEVICE)

    # # one-shot
    for name, imp in heuristics.items():
        print("\n=== One-shot pruning with heuristic:", name)
        m = build_model().to(DEVICE)
        m.load_state_dict(baseline_state)
        pruned_m = one_shot_prune_and_finetune(m, imp, prune_ratio=TOTAL_PRUNE, fine_tune_epochs=ONE_SHOT_FINE_TUNE_EPOCHS)
        torch.save(pruned_m, f"models/{name}_oneshot.pth")
        accuracy, precision, recall, f1 = evaluate_binary(pruned_m, val_loader, plot_cm=True, cm_name=f'cm_{name}_oneshot.png')
        lat = measure_latency_ms(pruned_m)
        size = model_size_mb(pruned_m)
        sparsity = calculate_sparsity(pruned_m)
        results["one_shot"][name] = {"accuracy": accuracy, "precision": precision, 
                    "recall": recall, "f1": f1, "lat": lat, "size": size, "sparsity": sparsity}
        print(f"One-shot ({name}) -> recall={recall:.4f}, lat={lat:.2f} ms, size={size:.2f} MB")

    # iterative
    for name, imp in heuristics.items():
        print("\n=== Iterative pruning with heuristic:", name)
        m = build_model().to(DEVICE)
        m.load_state_dict(baseline_state)
        pruned_m = iterative_prune_and_finetune(m, imp, total_prune=TOTAL_PRUNE,
                                                steps=ITER_STEPS, prune_per_step=ITER_PRUNE_PER_STEP,
                                                fine_tune_epochs=ITER_FINE_TUNE_EPOCHS)
        torch.save(pruned_m, f"models/{name}_iterative.pth")
        accuracy, precision, recall, f1 = evaluate_binary(pruned_m, val_loader, plot_cm=True, cm_name=f'cm_{name}_iterative.png')
        lat = measure_latency_ms(pruned_m)
        size = model_size_mb(pruned_m)
        sparsity = calculate_sparsity(pruned_m)
        results["iterative"][name] = {"accuracy": accuracy, "precision": precision, 
                    "recall": recall, "f1": f1, "lat": lat, "size": size, "sparsity": sparsity}
        print(f"Iterative ({name}) -> acc={accuracy:.4f}, lat={lat:.2f} ms, size={size:.2f} MB")

    with open("results/results.json", "w") as f:
        json.dump(results, f, indent=4)

    generate_plots(results)