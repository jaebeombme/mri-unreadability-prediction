"""Image preprocessing shared by masking training and inference."""


def normalize_masking_images(images, contrast_scale=1.5):
    """Standardize each NCHW image independently, preserving its shape."""
    if images.ndim != 4:
        raise ValueError("Expected masking images with shape (N, C, H, W).")
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    std = images.std(dim=(1, 2, 3), keepdim=True, unbiased=False)
    return (images - mean) / (std + 1e-7) * contrast_scale
