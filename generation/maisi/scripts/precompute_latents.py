#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm

import torch
import numpy as np
import nibabel as nib
from torch.amp import autocast

from transforms import VAE_Transform
from utils import define_instance


# -----------------------------
# Model + transform helpers
# -----------------------------
def load_autoencoder(args_namespace, weights_path: str, device: torch.device) -> torch.nn.Module:
    # Strip config keys that your MONAI version may not support
    if "autoencoder_def" in vars(args_namespace) and isinstance(args_namespace.autoencoder_def, dict):
        for bad in ("num_splits",):
            args_namespace.autoencoder_def.pop(bad, None)

    ae = define_instance(args_namespace, "autoencoder_def").to(device)

    state = torch.load(weights_path, map_location=device, weights_only=False)
    sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    sd = { (k.replace("module.", "") if k.startswith("module.") else k): v for k, v in sd.items() }
    ae.load_state_dict(sd, strict=True)
    ae.eval()
    return ae


def make_vae_transform(ns, is_train: bool):
    import inspect
    candidate_kwargs = dict(
        is_train=is_train,
        random_aug=False if not is_train else getattr(ns, "random_aug", False),
        k=4,
        val_patch_size=getattr(ns, "val_patch_size", None),
        patch_size=getattr(ns, "patch_size", None),
        spacing_type=getattr(ns, "spacing_type", "original"),
        spacing=getattr(ns, "spacing", None),
        output_dtype=torch.float16,
        image_keys=["image"],
        label_keys=[],
        additional_keys=[],
        select_channel=0,
    )
    sig = inspect.signature(VAE_Transform.__init__)
    allowed = set(sig.parameters.keys()) - {"self", "args", "kwargs"}
    clean_kwargs = {k: v for k, v in candidate_kwargs.items() if k in allowed and v is not None}
    return VAE_Transform(**clean_kwargs)


# -----------------------------
# IO helpers
# -----------------------------
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".nii", ".nii.gz"}

def list_images_recursive(root_dir: str) -> List[Path]:
    root = Path(root_dir)
    paths = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        suf2 = (p.suffixes[-2] + p.suffixes[-1]).lower() if len(p.suffixes) >= 2 else None
        if suf in IMG_EXTS or (suf2 == ".nii.gz"):
            paths.append(p)
    return sorted(paths)


def ensure_out_path_preserve_tree(embedding_base_dir: str, root_dir: str, image_path: Path, out_ext: str=".pt") -> Path:
    root = Path(root_dir).resolve()
    rel = image_path.resolve().relative_to(root)
    s = str(rel)
    if s.endswith(".nii.gz"):
        stem = s[:-7]                   # drop .nii.gz
    else:
        stem = str(rel.with_suffix("")) # drop single extension
    emb_rel = Path(stem + out_ext)
    # emb_rel = Path(stem + "_emb" + out_ext)
    out_path = Path(embedding_base_dir).resolve() / emb_rel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path


def extract_spacing_from_source(path: Path) -> List[float]:
    """
    If NIfTI, read spacing from header; for 2D pictures return [1,1,1].
    """
    s = str(path).lower()
    if s.endswith(".nii") or s.endswith(".nii.gz"):
        img = nib.load(str(path))
        pixdim = img.header.get_zooms()[:3]
        return [float(x) for x in pixdim]
    return [1.0, 1.0, 1.0]


@torch.no_grad()
def encode_one(
    autoencoder: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    amp: bool,
) -> torch.Tensor:
    """
    VAE forward → return z_mu as latent.
    Shapes:
      2D VAE expects: [B, C, H, W]
      3D VAE expects: [B, C, D, H, W]
    """
    images = batch["image"]

    # Ensure batch dimension
    if images.ndim == 3:         # [C, H, W]  (2D, no batch)
        images = images.unsqueeze(0)  # -> [1, C, H, W]
    elif images.ndim == 4:
        pass  # [B, C, H, W] already OK for 2D

    # If the VAE is 3D, insert a singleton depth for 2D images
    spatial_dims = getattr(autoencoder, "spatial_dims", None)
    if spatial_dims == 3 and images.ndim == 4:
        images = images.unsqueeze(2)  # [B, C, H, W] -> [B, C, 1, H, W]

    with autocast("cuda", enabled=amp):
        reconstruction, z_mu, z_sigma = autoencoder(images)
    return z_mu



def save_latent_as_nifti(latent: torch.Tensor, out_path: Path):
    """
    Accepts:
      - 2D latent:  [C, H, W]
      - 3D latent:  [C, D, H, W]
    Saves with channels-last so NIfTI shape is:
      - 2D: [H, W, C]
      - 3D: [D, H, W, C]

    NOTE: NIfTI-1 doesn't support float16 — cast to float32.
    """
    lat_np = latent.squeeze(0).cpu().numpy()

    if lat_np.ndim == 3:        # [C, H, W]  (2D)
        lat_np = np.moveaxis(lat_np, 0, -1)  # -> [H, W, C]
    elif lat_np.ndim == 4:      # [C, D, H, W] (3D)
        lat_np = np.moveaxis(lat_np, 0, -1)  # -> [D, H, W, C]
    else:
        raise ValueError(f"Expected latent [C,H,W] or [C,D,H,W], got {lat_np.shape}")

    lat_np = lat_np.astype(np.float32)  # <-- key fix (float16 -> float32)
    nii = nib.Nifti1Image(lat_np, affine=np.eye(4, dtype=np.float32))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nii, str(out_path))




def write_sidecar_json(sidecar_path: Path, *, src_path: str, spacing: List[float]):
    payload = {"source_path": src_path, "spacing": spacing}
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sidecar_path, "w") as f:
        json.dump(payload, f)


# -----------------------------
# Main
# -----------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description="Precompute VAE latents from a directory of images.")
    parser.add_argument("--root_dir", type=str, required=True, help="Root folder; all images under it will be encoded.")
    parser.add_argument("--embedding_base_dir", type=str, required=True, help="Where to write *_emb.nii.gz + sidecars.")
    parser.add_argument("--autoencoder_weights", type=str, required=True, help="Path to VAE weights (.pt).")

    # This config must contain 'autoencoder_def'
    parser.add_argument("--config_defs", type=str, default="./configs/config_maisi2d-ddpm.json",
                        help="Config JSON that includes 'autoencoder_def'.")
    parser.add_argument("--config_vae_train", type=str, default="./configs/config_maisi_vae_train.json",
                        help="Config JSON for transform knobs (optional).")

    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args(argv)

    # Load configs (only need pieces to instantiate autoencoder + transform)
    cfg_defs = json.load(open(args.config_defs, "r"))
    cfg_train = json.load(open(args.config_vae_train, "r")) if Path(args.config_vae_train).exists() else {}
    ns = argparse.Namespace()
    for k, v in cfg_defs.items():
        setattr(ns, k, v)
    for k, v in cfg_train.get("data_option", {}).items():
        setattr(ns, k, v)
    for k, v in cfg_train.get("autoencoder_train", {}).items():
        setattr(ns, k, v)

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    autoencoder = load_autoencoder(ns, args.autoencoder_weights, device)
    val_transform = make_vae_transform(ns, is_train=False)

    # Collect all images under root_dir
    img_paths = list_images_recursive(args.root_dir)
    if not img_paths:
        raise SystemExit(f"No images with extensions {sorted(IMG_EXTS)} found under {args.root_dir}")

    for img_path in tqdm(img_paths):
        pt_path = ensure_out_path_preserve_tree(args.embedding_base_dir, args.root_dir, img_path, out_ext=".pt")
        if pt_path.exists():
            print(f"[skip] {pt_path.relative_to(args.embedding_base_dir)}")
            continue

        sample = val_transform({"image": str(img_path)})
        batch = {"image": sample["image"].to(device)}

        z_mu = encode_one(autoencoder, batch, amp=args.amp)  # [1, 4, 64, 64] or [4,64,64]
        lat = z_mu.squeeze(0).half().cpu()  # [4, 64, 64], fp16
        torch.save(lat, pt_path)

    print("Done.")


if __name__ == "__main__":
    main([
        "--root_dir", "/home/user/Thesis/data/KermanyV3_tiny/train",
        "--embedding_base_dir", "/home/user/Thesis/data/embeddings/KermanyV3_tiny/train",
        "--autoencoder_weights", "/home/user/Thesis/tutorials/generation/maisi/models/autoencoder.pt",
        "--config_defs", "/home/user/Thesis/tutorials/generation/maisi/configs/config_maisi2d-ddpm.json",
        "--config_vae_train", "/home/user/Thesis/tutorials/generation/maisi/configs/config_maisi_vae_train.json",
        "--device", "cuda",
        "--amp",
    ])