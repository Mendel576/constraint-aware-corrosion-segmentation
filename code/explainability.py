import cv2
import numpy as np
import torch
from models import logits_of


def segmentation_overlay(image, mask, color=(255, 0, 0), alpha=0.45):
    image = np.asarray(image).copy()
    mask = np.asarray(mask).astype(bool)
    overlay = image.copy()
    overlay[mask] = color
    return cv2.addWeighted(image, 1.0 - alpha, overlay, alpha, 0)


def error_map(prediction, target):
    prediction = np.asarray(prediction).astype(bool)
    target = np.asarray(target).astype(bool)
    fp = prediction & ~target
    fn = ~prediction & target
    tp = prediction & target
    result = np.zeros((prediction.shape[0], prediction.shape[1], 3), dtype=np.uint8)
    result[tp] = [0, 200, 0]
    result[fp] = [220, 40, 40]
    result[fn] = [40, 100, 240]
    return result


@torch.no_grad()
def occlusion_sensitivity(model, image, device, patch_size=64, stride=32):
    model.eval()
    image = image.to(device)
    baseline = torch.sigmoid(logits_of(model, image)).mean().item()
    _, _, h, w = image.shape
    sensitivity = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros_like(sensitivity)
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            occluded = image.clone()
            occluded[:, :, y : y + patch_size, x : x + patch_size] = 0
            output = torch.sigmoid(logits_of(model, occluded)).mean().item()
            sensitivity[y : y + patch_size, x : x + patch_size] += (baseline - output)
            counts[y : y + patch_size, x : x + patch_size] += 1.0
    sensitivity /= np.maximum(counts, 1.0)
    s_min, s_max = sensitivity.min(), sensitivity.max()
    if s_max > s_min:
        sensitivity = (sensitivity - s_min) / (s_max - s_min)
    return sensitivity
