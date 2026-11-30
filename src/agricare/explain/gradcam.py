"""Day 8: Grad-CAM for the CNN and ResNet18 models.

Grad-CAM weights the feature maps of the last conv block by the mean gradient of the
predicted class score, keeps positive evidence (ReLU) and upsamples to the image.
Reference: Selvaraju et al., 2017.
"""
import base64
import io

import numpy as np
import torch
from PIL import Image


def target_layer(model, model_name: str):
    if model_name == "resnet18":
        return model.layer4[-1]          # output of the last residual block (7x7 at 224px)
    if model_name == "cnn":
        return model.features[-1]        # last conv block
    if model_name == "mobilenet_v3_small":
        return model.features[-1]        # last conv block (576 channels)
    raise ValueError(model_name)


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.activations = None
        self.gradients = None
        layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(lambda g: setattr(self, "gradients", g.detach()))

    def __call__(self, x: torch.Tensor, class_idx: int = None):
        """x: (1,3,H,W). Returns (logits [1,C] detached, cam [h,w] in 0..1 for class_idx or argmax)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            idx = int(logits.argmax(1)) if class_idx is None else class_idx
            logits[0, idx].backward()
        w = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.activations).sum(dim=1))[0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return logits.detach(), cam.cpu().numpy()


def overlay_heatmap(img: Image.Image, cam: np.ndarray, alpha: float = 0.45, max_side: int = 512):
    """Returns (resized original, heatmap-only, overlay) as PIL images."""
    from matplotlib import colormaps

    img = img.copy()
    img.thumbnail((max_side, max_side))
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    heat = (colormaps["jet"](np.asarray(cam_img) / 255.0)[..., :3] * 255).astype(np.uint8)
    heat_img = Image.fromarray(heat)
    overlay = Image.blend(img.convert("RGB"), heat_img, alpha)
    return img, heat_img, overlay


def to_data_url(img: Image.Image, fmt: str = "JPEG", quality: int = 85) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=quality)
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode()}"
