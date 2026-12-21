import torch
import torch.nn.functional as F
import numpy as np


class SegmentationGradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.hook_activation = target_layer.register_forward_hook(self.forward_hook)
        self.hook_gradient = target_layer.register_full_backward_hook(self.backward_hook)

    def forward_hook(self, module, inp, output):
        self.activations = output.detach()

    def backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image, target_mask=None):
        self.model.eval()
        self.model.zero_grad()
        output = self.model(image)
        if isinstance(output, dict):
            output = output["out"]
        if target_mask is None:
            score = output.mean()
        else:
            target_mask = target_mask.to(output.device)
            score = (output * target_mask).sum() / (target_mask.sum() + 1e-8)
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(0).squeeze(0).detach().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam

    def close(self):
        self.hook_activation.remove()
        self.hook_gradient.remove()


def get_target_layer_for_model(model, model_name):
    name = model_name.lower()
    if name == "unet":
        return model.d4
    if name == "unet_r34":
        return model.e4[-1]
    if name in ("deeplabv3", "fcn"):
        return model.backbone.layer4[-1]
    if name == "fpn":
        return model.layer4[-1]
    return None
