"""Day 9-10: load the trained checkpoint and run prediction + Grad-CAM."""
import threading

import torch
from PIL import Image

from agricare.data.dataset import get_transforms
from agricare.explain.gradcam import GradCAM, overlay_heatmap, target_layer, to_data_url
from agricare.inference.labels import parse_class
from agricare.models import build_model


class Predictor:
    def __init__(self, checkpoint_path: str, device: str = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.class_names = ckpt["class_names"]
        self.model_name = ckpt["model_name"]
        self.img_size = ckpt["img_size"]
        self.val_macro_f1 = ckpt.get("val_macro_f1")
        self.model = build_model(self.model_name, len(self.class_names), pretrained=False).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        for p in self.model.parameters():      # Grad-CAM needs gradients to flow
            p.requires_grad_(True)
        self.cam = GradCAM(self.model, target_layer(self.model, self.model_name))
        self.transform = get_transforms(self.img_size, train=False)
        self._lock = threading.Lock()          # hooks store state -> one request at a time

    def predict(self, img: Image.Image, top_k: int = 3, explain: bool = True) -> dict:
        x = self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)
        with self._lock:
            logits, cam = self.cam(x)
        probs = torch.softmax(logits, dim=1)[0].cpu()
        conf, idx = probs.max(0)
        top = torch.topk(probs, min(top_k, len(self.class_names)))
        result = {
            "class_name": self.class_names[int(idx)],
            "confidence": float(conf),
            "entropy": float(-(probs * torch.log(probs.clamp_min(1e-12))).sum()),
            "top_k": [{**parse_class(self.class_names[int(i)]), "confidence": float(p)}
                      for p, i in zip(top.values, top.indices)],
        }
        if explain:
            original, heat, overlay = overlay_heatmap(img.convert("RGB"), cam)
            result["original_image"] = to_data_url(original)
            result["heatmap_image"] = to_data_url(heat)
            result["overlay_image"] = to_data_url(overlay)
        return result
