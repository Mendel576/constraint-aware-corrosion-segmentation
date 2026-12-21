import numpy as np
import pandas as pd
import torch
from PIL import Image
from robustness import corrupt
from models import logits_of
from metrics import binary_metrics
from dataset_adapters import load_binary_mask


@torch.no_grad()
def evaluate_corrupted_dataset(
    model,
    pairs,
    image_size,
    device,
    corruption,
    severity,
    positive_values=None,
    threshold=0.5,
):
    model.eval()
    results = []
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    for image_path, mask_path in pairs:
        image = Image.open(image_path).convert("RGB").resize(
            (image_size, image_size), Image.Resampling.BILINEAR
        )
        image_np = np.asarray(image)
        corrupted = corrupt(image_np, corruption, severity).astype(np.float32) / 255.0
        corrupted = ((corrupted - mean) / std).transpose(2, 0, 1)

        x = torch.tensor(corrupted, dtype=torch.float32).unsqueeze(0).to(device)
        probs = torch.sigmoid(logits_of(model, x))
        pred = (probs >= threshold).cpu().numpy()[0, 0]
        target = load_binary_mask(mask_path, image_size, positive_values) >= 0.5

        m = binary_metrics(pred, target)
        m["path"] = str(image_path)
        m["corruption"] = corruption
        m["severity"] = severity
        results.append(m)
    return pd.DataFrame(results)


def run_robustness_benchmark(
    model,
    model_name,
    test_pairs,
    image_size,
    device,
    output_path,
    corruptions=None,
    severities=None,
    positive_values=None,
):
    corruptions = corruptions or ["brightness", "contrast", "blur", "noise", "jpeg", "downsample"]
    severities = severities or [0.15, 0.30]
    all_results = []
    for corruption in corruptions:
        for severity in severities:
            df = evaluate_corrupted_dataset(
                model,
                test_pairs,
                image_size,
                device,
                corruption,
                severity,
                positive_values=positive_values,
            )
            df["model"] = model_name
            all_results.append(df)
    full = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    full.to_csv(output_path, index=False)
    return full
