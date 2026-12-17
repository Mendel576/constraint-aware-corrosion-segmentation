"""Unified latency / throughput protocol.

Every architecture is measured with the same two definitions, on the same real
test frames, batch size 1, FP32, after warm-up, with CUDA synchronisation:

  * end-to-end (E2E, used for the hard latency constraint):
      decoded RGB uint8 frame in host memory (native resolution)
      -> resize + normalise -> host-to-device -> forward -> post-processing
      -> binary corrosion mask (out_size x out_size) back in host memory.
    Disk I/O and JPEG decoding are excluded for all models (camera frames
    arrive already decoded in an onboard pipeline).
  * model-only: pre-processed tensor already on the GPU -> raw network output
    (Mask R-CNN keeps its internal transform/post-processing because torchvision
    does not expose a raw forward).

Statistics: mean, std, p50, p95, p99 and FPS = 1000 / mean(E2E).
"""
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def load_frames(pairs, n_frames=100):
    frames = []
    for ip, _ in pairs[:n_frames]:
        frames.append(np.asarray(Image.open(ip).convert("RGB")))
    return frames


# --------------------------------------------------------------------------- #
# Predictors: identical interface for the five architectures
# --------------------------------------------------------------------------- #
class SemanticPredictor:
    def __init__(self, model, device, input_size=512, out_size=512, threshold=0.5):
        from models import logits_of
        self.model = model.eval().to(device)
        self.logits_of = logits_of
        self.device = device
        self.input_size = input_size
        self.out_size = out_size
        self.threshold = threshold

    def preprocess(self, frame):
        x = cv2.resize(frame, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        x = (x.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self.device, non_blocking=False)

    def forward(self, x):
        return self.logits_of(self.model, x)

    def postprocess(self, logits):
        if logits.shape[-1] != self.out_size:
            logits = F.interpolate(logits, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False)
        return (torch.sigmoid(logits)[0, 0] >= self.threshold).cpu().numpy()

    def __call__(self, frame):
        return self.postprocess(self.forward(self.preprocess(frame)))


class MaskRCNNPredictor:
    def __init__(self, model, device, input_size=512, out_size=512, score_thresh=0.31, mask_thresh=0.5):
        self.model = model.eval().to(device)
        self.device = device
        self.input_size = input_size
        self.out_size = out_size
        self.score_thresh = score_thresh
        self.mask_thresh = mask_thresh

    def preprocess(self, frame):
        x = cv2.resize(frame, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(x.transpose(2, 0, 1)).float().div_(255.0).to(self.device)

    def forward(self, x):
        return self.model([x])[0]

    def postprocess(self, out):
        keep = out["scores"] >= self.score_thresh
        if int(keep.sum()) == 0:
            return np.zeros((self.out_size, self.out_size), dtype=bool)
        m = (out["masks"][keep, 0] >= self.mask_thresh).any(dim=0).float()[None, None]
        if m.shape[-1] != self.out_size:
            m = F.interpolate(m, size=(self.out_size, self.out_size), mode="nearest")
        return m[0, 0].bool().cpu().numpy()

    def __call__(self, frame):
        return self.postprocess(self.forward(self.preprocess(frame)))


def yolo_union_mask(result, out_size=512):
    """Union of YOLOv8-seg instance masks mapped back to the full frame.

    `masks.data` may live in the letterboxed inference canvas (e.g. 384x640
    for a 16:9 frame). The padding is removed first (same geometry as
    ultralytics.utils.ops.scale_image), then the valid region is resized to the
    evaluation grid, exactly like the ground-truth masks.
    """
    if result.masks is None or result.masks.data.shape[0] == 0:
        return np.zeros((out_size, out_size), dtype=bool)
    m = result.masks.data.max(dim=0).values.float()  # (Hc, Wc) on device
    hc, wc = m.shape[-2:]
    h0, w0 = result.orig_shape[:2]
    gain = min(hc / h0, wc / w0)
    pad_w, pad_h = (wc - w0 * gain) / 2.0, (hc - h0 * gain) / 2.0
    top, left = int(round(pad_h - 0.1)), int(round(pad_w - 0.1))
    bottom, right = int(round(hc - pad_h + 0.1)), int(round(wc - pad_w + 0.1))
    m = m[top:bottom, left:right][None, None]
    m = F.interpolate(m, size=(out_size, out_size), mode="bilinear", align_corners=False)
    return (m[0, 0] >= 0.5).cpu().numpy()


class YOLOPredictor:
    def __init__(self, yolo, device, imgsz=640, out_size=512, conf=0.31):
        self.yolo = yolo
        self.device = device
        self.imgsz = imgsz
        self.out_size = out_size
        self.conf = conf
        self.ul_device = 0 if device == "cuda" else "cpu"
        # one call initialises the ultralytics predictor (and fuses the model)
        self.yolo.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, conf=conf,
                          device=self.ul_device, verbose=False)
        self.core = self.yolo.predictor.model  # AutoBackend (nn.Module)

    def preprocess(self, frame):
        # model-only input: square resize to the training size
        x = cv2.resize(frame, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(x.transpose(2, 0, 1)).float().div_(255.0).unsqueeze(0).to(self.device)

    def forward(self, x):
        return self.core(x)

    def __call__(self, frame):
        # ultralytics expects BGR numpy arrays
        res = self.yolo.predict(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), imgsz=self.imgsz, conf=self.conf,
                                device=self.ul_device, verbose=False)[0]
        return yolo_union_mask(res, self.out_size)


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #
def _stats(lat_ms, prefix):
    a = np.asarray(lat_ms, dtype=float)
    return {
        f"{prefix}_mean_ms": float(a.mean()),
        f"{prefix}_std_ms": float(a.std()),
        f"{prefix}_p50_ms": float(np.percentile(a, 50)),
        f"{prefix}_p95_ms": float(np.percentile(a, 95)),
        f"{prefix}_p99_ms": float(np.percentile(a, 99)),
        f"{prefix}_fps": float(1000.0 / max(a.mean(), 1e-9)),
        f"{prefix}_n": int(len(a)),
    }


@torch.inference_mode()
def benchmark_predictor(predictor, frames, device, warmup=20, repeats=3, energy_meter_cls=None):
    """Return E2E + model-only latency statistics and E2E energy per frame."""
    torch.backends.cudnn.benchmark = False
    n = len(frames)
    for i in range(warmup):
        predictor(frames[i % n])
    _sync(device)

    # ---- end-to-end ----
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    lat = []
    meter = energy_meter_cls(device) if energy_meter_cls else None
    if meter:
        meter.__enter__()
    for _ in range(repeats):
        for fr in frames:
            _sync(device)
            t0 = time.perf_counter()
            predictor(fr)  # returns a host numpy mask -> implicit sync
            _sync(device)
            lat.append((time.perf_counter() - t0) * 1000.0)
    out = _stats(lat, "e2e")
    out["_raw_e2e_ms"] = list(lat)
    out["e2e_gpu_memory_peak_mb"] = (float(torch.cuda.max_memory_allocated() / 1024 ** 2)
                                     if device == "cuda" else float("nan"))
    if meter:
        meter.__exit__(None, None, None)
        e = meter.result.get("energy_j", float("nan"))
        out["e2e_energy_per_frame_j"] = float(e / len(lat)) if e == e else float("nan")
        out["e2e_mean_power_w"] = meter.result.get("mean_power_w", float("nan"))
        out["e2e_energy_method"] = meter.result.get("energy_method", "")

    # ---- model-only ----
    tensors = [predictor.preprocess(fr) for fr in frames]
    for i in range(warmup):
        predictor.forward(tensors[i % n])
    _sync(device)
    lat = []
    for _ in range(repeats):
        for x in tensors:
            _sync(device)
            t0 = time.perf_counter()
            predictor.forward(x)
            _sync(device)
            lat.append((time.perf_counter() - t0) * 1000.0)
    out.update(_stats(lat, "model"))
    out["_raw_model_ms"] = list(lat)
    return out


def count_parameters(module):
    return int(sum(p.numel() for p in module.parameters()))


def benchmark_memory(model, input_tensor, device):
    if device != "cuda":
        return {"gpu_memory_peak_mb": float("nan")}
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model(input_tensor.to(device))
    return {"gpu_memory_peak_mb": float(torch.cuda.max_memory_allocated() / (1024 ** 2))}


def environment_info(device):
    info = {"torch": torch.__version__, "device": device}
    try:
        import torchvision
        info["torchvision"] = torchvision.__version__
    except Exception:
        pass
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    if device == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
    import platform
    info["python"] = platform.python_version()
    info["cpu"] = platform.processor() or platform.machine()
    return info
