"""BiomedCLIP wrapper (open_clip) with on-disk embedding cache."""
from __future__ import annotations

from pathlib import Path

import numpy as np

BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def pick_device() -> str:
    import os
    import torch
    if os.environ.get("MEDGUARD_DEVICE"):          # e.g. "cpu" to keep the GPU free
        return os.environ["MEDGUARD_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class BiomedCLIPEncoder:
    def __init__(self, model_name: str = BIOMEDCLIP, device: str | None = None):
        import open_clip
        import torch
        self.torch = torch
        self.device = device or pick_device()
        self.model, self.preprocess = open_clip.create_model_from_pretrained(model_name)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model = self.model.to(self.device).eval()
        self.logit_scale = float(self.model.logit_scale.exp().item())

    def encode_images(self, paths, batch_size: int = 32) -> np.ndarray:
        from PIL import Image
        out = []
        with self.torch.no_grad():
            for i in range(0, len(paths), batch_size):
                ims = [self.preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + batch_size]]
                x = self.torch.stack(ims).to(self.device)
                f = self.model.encode_image(x)
                out.append(self.torch.nn.functional.normalize(f, dim=-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)

    def encode_pil(self, image) -> np.ndarray:
        with self.torch.no_grad():
            x = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
            f = self.model.encode_image(x)
            return self.torch.nn.functional.normalize(f, dim=-1).float().cpu().numpy()[0]

    def encode_texts(self, texts, batch_size: int = 128) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                tok = self.tokenizer(list(texts[i:i + batch_size]), context_length=256).to(self.device)
                f = self.model.encode_text(tok)
                out.append(self.torch.nn.functional.normalize(f, dim=-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


def cache_path(cache_dir: str | Path, name: str) -> Path:
    p = Path(cache_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{name}.npz"


def save_cache(path: Path, keys, emb: np.ndarray) -> None:
    np.savez_compressed(path, keys=np.asarray(keys, dtype=object), emb=emb.astype(np.float32))


def load_cache(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    return {k: v for k, v in zip(z["keys"].tolist(), z["emb"])}
