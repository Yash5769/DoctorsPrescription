"""
Helpers for settings and scores stored inside training checkpoints.
"""

from pathlib import Path

IMAGE_SIZE_KEYS = ("img_height", "max_width")


def resolve_image_size(args, ckpt):
    """Fill in args.img_height / args.max_width for an existing checkpoint.

    A value passed on the command line wins; otherwise the one saved in the
    checkpoint is used. Checkpoints made before sizes were saved have neither,
    so this stops and asks instead of guessing.
    """
    missing = []
    for key in IMAGE_SIZE_KEYS:
        given = getattr(args, key)
        saved = ckpt.get(key)
        if given is None:
            if saved is None:
                missing.append(f"--{key}")
            else:
                setattr(args, key, saved)
        elif saved is not None and given != saved:
            print(f"[WARNING] --{key} {given} differs from the checkpoint's saved value {saved}.")

    if missing:
        raise SystemExit(
            f"This checkpoint does not record its image size. Pass {' and '.join(missing)} "
            f"with the values it was trained with."
        )

    print(f"Image size: img_height={args.img_height}, max_width={args.max_width}")


def load_best_val_cer(checkpoint_dir, device):
    """Validation CER of the best.pt already in checkpoint_dir, or infinity if
    there is none. A resumed run must beat this before it may overwrite it."""
    import torch

    best_path = Path(checkpoint_dir) / "best.pt"
    if not best_path.exists():
        return float("inf")

    best = torch.load(best_path, map_location=device)
    if "val_cer" not in best:
        raise SystemExit(
            f"{best_path} has no saved val_cer, so it can't be protected from being "
            f"overwritten. Move it elsewhere or use a different --checkpoint_dir."
        )
    return best["val_cer"]
