import cv2
import numpy as np


def corrupt(image, kind, level):
    x = np.asarray(image).astype(np.float32)
    if kind == "brightness":
        x = np.clip(x + level * 255.0, 0, 255)
    elif kind == "contrast":
        x = np.clip((x - 127.5) * (1.0 + level) + 127.5, 0, 255)
    elif kind == "blur":
        x = cv2.GaussianBlur(x, (0, 0), sigmaX=max(0.1, level * 5.0))
    elif kind == "noise":
        rng = np.random.default_rng(42)
        x = np.clip(x + rng.normal(0, level * 30.0, x.shape), 0, 255)
    elif kind == "jpeg":
        q = int(np.clip(100 - level * 80, 5, 100))
        enc = cv2.imencode(".jpg", x.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])[1]
        x = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    elif kind == "downsample":
        h, w = x.shape[:2]
        scale = max(0.1, 1.0 - level)
        x = cv2.resize(cv2.resize(x, (int(w * scale), int(h * scale))), (w, h))
    return np.clip(x, 0, 255).astype(np.uint8)
