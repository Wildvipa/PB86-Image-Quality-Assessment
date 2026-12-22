"""
explainability.py - Grad-CAM and Spatial Defect Attention Visualizer for Medical Images.
Generates attention heatmaps for ResNet-18 and spatial defect feature localizers for X-Ray and CT.
"""
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
from PIL import Image


class GradCAM:
    """
    Grad-CAM implementation for PyTorch convolutional neural networks.
    Computes class activation maps for explainable defect localization.
    """
    def __init__(self, model, target_layer=None):
        self.model = model
        self.target_layer = target_layer or model.layer4[-1].conv2
        self.gradients = None
        self.activations = None
        self.handlers = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.handlers.append(self.target_layer.register_forward_hook(forward_hook))
        self.handlers.append(self.target_layer.register_full_backward_hook(backward_hook))

    def generate_heatmap(self, input_tensor, target_class_idx):
        """
        input_tensor: (1, 1, H, W) torch tensor with requires_grad=True
        target_class_idx: int index of the defect
        Returns: 2D numpy array [H, W] in range [0, 1]
        """
        self.model.eval()
        self.model.zero_grad()

        if not input_tensor.requires_grad:
            input_tensor.requires_grad = True

        logits = self.model(input_tensor)
        score = logits[0, target_class_idx]
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            # Fallback uniform heatmap
            return np.ones((input_tensor.shape[2], input_tensor.shape[3]), dtype=np.float32) * 0.5

        # Global average pool of gradients
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        # Weighted combination of feature maps
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        # ReLU to keep only features that positively correlate with the class
        cam = F.relu(cam)

        # Upsample to input resolution
        cam = F.interpolate(cam, size=(input_tensor.shape[2], input_tensor.shape[3]), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().detach().numpy()

        # Min-max normalization
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam.astype(np.float32)

    def remove_hooks(self):
        for h in self.handlers:
            h.remove()


def generate_spatial_defect_map(gray_img, defect_key, probability=1.0):
    """
    Algorithmic spatial attention map for feature-based explainability (qcore features).
    Pinpoints defect-relevant spatial regions in the image:
      - blur: high-frequency edge loss regions
      - exposure: over/underexposed saturated pixel clusters
      - position: thoracic midline tilt & asymmetry disparity map
      - cutoff: perimeter boundary occlusion regions
      - artefact / metal / streak: high-gradient anomalous localized spikes
      - noise: high-frequency variance residue
    gray_img: 2D numpy float32 array in [0, 1]
    Returns: 2D float32 array in [0, 1]
    """
    H, W = gray_img.shape
    hmap = np.zeros((H, W), dtype=np.float32)

    if defect_key in ("blur", "motion"):
        # Blur attention: regions with smeared edges (Sobel difference)
        gy, gx = np.gradient(gray_img)
        mag = np.sqrt(gx**2 + gy**2)
        inv_mag = 1.0 - np.clip(mag / (mag.max() + 1e-6), 0, 1)
        # Weight by thoracic body area (avoid black background)
        body_mask = (gray_img > 0.08).astype(np.float32)
        hmap = inv_mag * body_mask

    elif defect_key in ("exposure", "window"):
        # Exposure attention: saturated dark or bright regions
        over = np.clip((gray_img - 0.75) / 0.25, 0, 1) ** 2
        under = np.clip((0.15 - gray_img) / 0.15, 0, 1) ** 2
        hmap = np.maximum(over, under)

    elif defect_key == "position":
        # Rotation / asymmetry attention: left-right mirrored difference
        flipped = np.fliplr(gray_img)
        diff = np.abs(gray_img - flipped)
        # Emphasize chest core
        hmap = diff

    elif defect_key == "cutoff":
        # Cutoff attention: edges touching image boundaries
        dist_y = np.minimum(np.arange(H), H - 1 - np.arange(H))[:, None]
        dist_x = np.minimum(np.arange(W), W - 1 - np.arange(W))[None, :]
        edge_dist = np.minimum(dist_y, dist_x).astype(np.float32)
        border_weight = np.clip(1.0 - (edge_dist / (min(H, W) * 0.18)), 0, 1)
        hmap = border_weight * (gray_img > 0.1).astype(np.float32)

    elif defect_key in ("artefact", "metal", "streak"):
        # Artefacts: isolated high-intensity structures
        gy, gx = np.gradient(gray_img)
        mag = np.sqrt(gx**2 + gy**2)
        bright = np.clip((gray_img - 0.7) / 0.3, 0, 1)
        hmap = (mag * bright) ** 0.8

    elif defect_key == "noise":
        # Noise attention: high-frequency residual
        from scipy.ndimage import gaussian_filter
        smooth = gaussian_filter(gray_img, sigma=1.5)
        residual = np.abs(gray_img - smooth)
        hmap = np.clip(residual / (np.percentile(residual, 99) + 1e-6), 0, 1)

    else:
        # Default center focus
        yy, xx = np.mgrid[:H, :W]
        hmap = np.exp(-(((yy - H/2)**2 + (xx - W/2)**2) / (2 * (min(H, W)/3)**2)))

    # Smooth the map
    from scipy.ndimage import gaussian_filter
    hmap = gaussian_filter(hmap, sigma=max(2.0, min(H, W) / 64.0))

    # Normalize
    hmin, hmax = hmap.min(), hmap.max()
    if hmax > hmin:
        hmap = (hmap - hmin) / (hmax - hmin)
    return (hmap * probability).astype(np.float32)


def overlay_heatmap(rgb_image, heatmap, colormap_name="jet", alpha=0.45):
    """
    Overlays a [0, 1] heatmap on an RGB image array.
    rgb_image: (H, W, 3) uint8 array
    heatmap: (H, W) float32 array in [0, 1]
    colormap_name: 'jet', 'turbo', 'inferno', 'magma', 'plasma'
    alpha: blending weight
    Returns: (H, W, 3) uint8 array
    """
    H, W = rgb_image.shape[:2]
    if heatmap.shape != (H, W):
        im_heat = Image.fromarray((heatmap * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
        heatmap = np.asarray(im_heat, dtype=np.float32) / 255.0

    cmap = matplotlib.colormaps[colormap_name]
    colored_map = cmap(heatmap)[..., :3]  # drop alpha channel, float in [0, 1]
    colored_map_uint8 = (colored_map * 255).astype(np.uint8)

    # Blend with original
    blended = (1.0 - alpha) * rgb_image.astype(np.float32) + alpha * colored_map_uint8.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)
