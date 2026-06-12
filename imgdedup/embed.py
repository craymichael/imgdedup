"""Neural embeddings for semantic near-duplicate detection.

Default model is DINOv2 (self-supervised ViT) — its CLS-token features are
strong for copy/near-duplicate detection, better suited than CLIP which
clusters by subject matter rather than by "same source image".
"""

import numpy as np

DEFAULT_MODEL = "facebook/dinov2-base"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = self.device.startswith("cuda")
        print(f"Loading embedding model {model_name} on {self.device} ...")
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        if self.fp16:
            self.model = self.model.half()

    def embed(self, arrs: list[np.ndarray]) -> np.ndarray:
        """arrs: list of (3,224,224) float32 normalized arrays.
        Returns (n, dim) float16 L2-normalized embeddings."""
        torch = self.torch
        x = torch.from_numpy(np.stack(arrs)).to(self.device)
        if self.fp16:
            x = x.half()
        with torch.inference_mode():
            out = self.model(pixel_values=x)
        e = out.last_hidden_state[:, 0, :].float()
        e = torch.nn.functional.normalize(e, dim=1)
        return e.cpu().numpy().astype(np.float16)
