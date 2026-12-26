"""WHU image shapes are always (height, width), including checkpoint metadata."""
NATIVE_HW = (384, 768)
LEGACY_HW = (96, 192)
RESOLUTIONS = {"native": NATIVE_HW, "legacy": LEGACY_HW}


def state_hw(state):
    # Checkpoints written before the native grid was introduced used 96 x 192.
    hw = tuple(state.get("image_hw", LEGACY_HW))
    if hw not in RESOLUTIONS.values():
        raise ValueError(f"Unsupported WHU checkpoint image_hw: {hw}")
    return hw


def checkpoint_hw(path):
    """Read the actual checkpoint, even if it was moved away from config.json."""
    import torch
    return state_hw(torch.load(path, map_location="meta", weights_only=True))
