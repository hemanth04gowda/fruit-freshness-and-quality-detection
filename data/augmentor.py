"""
Industrial-grade data augmentation engine for agricultural packhouse environments.
Simulates real-world grocery and warehouse visual challenges:
- Color temperature shifts (2200K high-pressure sodium to 6500K cool LED)
- Directional overhead conveyor shadows
- Wax coating specular highlights and misting reflections
- Conveyor belt and crate background clutter injection
- Motion blur from conveyor sorting belts
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, List, Optional
import random
import cv2
import numpy as np


@dataclass
class AugmentationConfig:
    """Hyperparameters controlling grocery and warehouse synthetic perturbations."""
    p_shadow: float = 0.6
    p_specular_glare: float = 0.5
    p_color_temp: float = 0.7
    p_motion_blur: float = 0.4
    p_bg_swap: float = 0.6
    p_sensor_noise: float = 0.3

    # CCT range in Kelvin (2400K = Warm Sodium, 6500K = Industrial Daylight LED)
    kelvin_min: int = 2400
    kelvin_max: int = 7000

    # Motion blur kernel size range
    motion_blur_max_ksize: int = 15


class PackhouseAugmentor:
    """
    Applies photorealistic perturbations replicating grocery store produce aisles
    and industrial packhouse conveyor belt imaging conditions.
    """

    def __init__(self, config: Optional[AugmentationConfig] = None):
        self.config = config or AugmentationConfig()

    def augment(
        self,
        bgr_image: np.ndarray,
        fruit_mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Runs the complete stochastic packhouse augmentation pipeline.

        Args:
            bgr_image: Input BGR image (H, W, 3)
            fruit_mask: Optional binary mask of the fruit (255 inside fruit)

        Returns:
            Tuple of (augmented_bgr_image, updated_fruit_mask)
        """
        img = bgr_image.copy()
        mask = fruit_mask.copy() if fruit_mask is not None else None

        # 1. Background Clutter Injection (if mask is provided)
        if mask is not None and random.random() < self.config.p_bg_swap:
            img = self.inject_packhouse_background(img, mask)

        # 2. Correlated Color Temperature Shift (Warehouse Lighting)
        if random.random() < self.config.p_color_temp:
            cct = random.randint(self.config.kelvin_min, self.config.kelvin_max)
            img = self.simulate_lighting_cct(img, cct)

        # 3. Directional Overhead Shadow Casting
        if random.random() < self.config.p_shadow:
            img = self.add_directional_shadow(img)

        # 4. Specular Glare / Wax & Water Misting Highlights
        if random.random() < self.config.p_specular_glare:
            img = self.add_specular_glare(img, mask)

        # 5. Conveyor Belt Motion Blur
        if random.random() < self.config.p_motion_blur:
            img = self.add_conveyor_motion_blur(img)

        # 6. Camera Sensor Noise & Compression Artifacts
        if random.random() < self.config.p_sensor_noise:
            img = self.add_sensor_noise(img)

        return img, mask

    def simulate_lighting_cct(self, bgr_image: np.ndarray, kelvin: int) -> np.ndarray:
        """
        Simulates lighting color temperature shifts using Planckian blackbody approximation.
        2700K gives warm yellow warehouse glow; 6500K gives cool fluorescent packhouse light.
        """
        temp = kelvin / 100.0

        # Calculate Red gain
        if temp <= 66:
            r = 255.0
        else:
            r = temp - 60.0
            r = 329.698727446 * (r ** -0.1332047592)
            r = np.clip(r, 0.0, 255.0)

        # Calculate Green gain
        if temp <= 66:
            g = temp
            g = 99.4708025861 * np.log(g) - 161.1195681661
            g = np.clip(g, 0.0, 255.0)
        else:
            g = temp - 60.0
            g = 288.1221695283 * (g ** -0.0755148492)
            g = np.clip(g, 0.0, 255.0)

        # Calculate Blue gain
        if temp >= 66:
            b = 255.0
        elif temp <= 19:
            b = 0.0
        else:
            b = temp - 10.0
            b = 138.5177312231 * np.log(b) - 305.0447927307
            b = np.clip(b, 0.0, 255.0)

        # Normalize RGB gains against D65 daylight (255, 255, 255)
        scale_b = (b / 255.0)
        scale_g = (g / 255.0)
        scale_r = (r / 255.0)

        out = bgr_image.astype(np.float32)
        out[:, :, 0] *= scale_b
        out[:, :, 1] *= scale_g
        out[:, :, 2] *= scale_r

        return np.clip(out, 0, 255).astype(np.uint8)

    def add_directional_shadow(self, bgr_image: np.ndarray) -> np.ndarray:
        """
        Simulates harsh shadows cast by sorter arms, conveyors, or storage racking.
        """
        h, w = bgr_image.shape[:2]
        shadow_mask = np.ones((h, w), dtype=np.float32)

        # Generate random polygon shadow
        num_vertices = random.randint(3, 5)
        points = []
        for _ in range(num_vertices):
            px = random.randint(0, w)
            py = random.randint(0, h)
            points.append([px, py])

        poly_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [np.array(points, dtype=np.int32)], 255)

        # Feather shadow boundary to simulate soft-edged umbra/penumbra
        ksize = random.choice([25, 35, 45])
        poly_feathered = cv2.GaussianBlur(poly_mask, (ksize, ksize), 0).astype(np.float32) / 255.0

        # Shadow darkness factor (0.4 = 60% light reduction)
        shadow_intensity = random.uniform(0.35, 0.65)
        shadow_factor = 1.0 - (poly_feathered * (1.0 - shadow_intensity))

        # Apply shadow
        out = bgr_image.astype(np.float32)
        for c in range(3):
            out[:, :, c] *= shadow_factor

        return np.clip(out, 0, 255).astype(np.uint8)

    def add_specular_glare(
        self,
        bgr_image: np.ndarray,
        fruit_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Simulates specular highlights and grocery produce misting water droplets.
        """
        h, w = bgr_image.shape[:2]
        glare_overlay = np.zeros((h, w), dtype=np.float32)

        # Number of glare spots / highlights
        num_spots = random.randint(1, 4)

        for _ in range(num_spots):
            if fruit_mask is not None and cv2.countNonZero(fruit_mask) > 100:
                y_idx, x_idx = np.where(fruit_mask > 0)
                pick = random.randint(0, len(x_idx) - 1)
                cx, cy = int(x_idx[pick]), int(y_idx[pick])
            else:
                cx = random.randint(int(w * 0.2), int(w * 0.8))
                cy = random.randint(int(h * 0.2), int(h * 0.8))

            axes = (random.randint(10, 40), random.randint(6, 25))
            angle = random.randint(0, 180)

            spot = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(spot, (cx, cy), axes, angle, 0, 360, 255, -1)
            spot_blurred = cv2.GaussianBlur(spot, (21, 21), 0).astype(np.float32) / 255.0

            intensity = random.uniform(80.0, 180.0)
            glare_overlay += (spot_blurred * intensity)

        out = bgr_image.astype(np.float32)
        for c in range(3):
            out[:, :, c] += glare_overlay

        return np.clip(out, 0, 255).astype(np.uint8)

    def inject_packhouse_background(
        self,
        bgr_image: np.ndarray,
        fruit_mask: np.ndarray,
        bg_type: Optional[str] = None
    ) -> np.ndarray:
        """
        Replaces existing background with realistic packhouse textures:
        - "blue_conveyor": Industrial blue PVC sorting conveyor
        - "black_rubber": Heavy-duty ribbed rubber belt
        - "cardboard": Grocery corrugated kraft packaging box
        - "wood_crate": Farm harvesting wooden slats
        """
        h, w = bgr_image.shape[:2]
        bg_types = ["blue_conveyor", "black_rubber", "cardboard", "wood_crate"]
        chosen_type = bg_type if bg_type in bg_types else random.choice(bg_types)

        bg = np.zeros((h, w, 3), dtype=np.uint8)

        if chosen_type == "blue_conveyor":
            # Industrial conveyor blue: B: 170-200, G: 110-140, R: 30-60
            base_color = np.array([185, 125, 45], dtype=np.uint8)
            bg[:] = base_color
            # Add fine texture noise
            noise = np.random.normal(0, 8, (h, w, 3)).astype(np.int16)
            bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        elif chosen_type == "black_rubber":
            # Dark gray / black sorting belt
            bg[:] = (35, 35, 35)
            # Add longitudinal conveyor belt grooves
            for y in range(0, h, 12):
                cv2.line(bg, (0, y), (w, y), (20, 20, 20), 2)

        elif chosen_type == "cardboard":
            # Kraft paper brown: B: 110, G: 155, R: 195
            bg[:] = (110, 155, 195)
            # Add fibrous texture
            noise = np.random.normal(0, 12, (h, w, 3)).astype(np.int16)
            bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        else:  # wood_crate
            # Wood slat texture
            bg[:] = (120, 150, 180)
            slat_h = max(20, h // 6)
            for y in range(0, h, slat_h):
                cv2.line(bg, (0, y), (w, y), (40, 50, 60), 4)

        # Alpha composite fruit over synthetic background
        inv_mask = cv2.bitwise_not(fruit_mask)
        fruit_part = cv2.bitwise_and(bgr_image, bgr_image, mask=fruit_mask)
        bg_part = cv2.bitwise_and(bg, bg, mask=inv_mask)

        return cv2.add(fruit_part, bg_part)

    def add_conveyor_motion_blur(
        self,
        bgr_image: np.ndarray,
        max_ksize: Optional[int] = None
    ) -> np.ndarray:
        """
        Simulates directional motion blur induced by high-speed sorting belt movement.
        """
        ksize = random.randrange(5, max_ksize or self.config.motion_blur_max_ksize, 2)
        kernel = np.zeros((ksize, ksize), dtype=np.float32)

        # Mostly horizontal conveyor belt translation
        angle = random.choice([0, 180, random.randint(-15, 15)])
        row = ksize // 2
        kernel[row, :] = 1.0 / ksize

        # Rotate kernel if slight angle
        if angle != 0:
            M = cv2.getRotationMatrix2D((row, row), angle, 1.0)
            kernel = cv2.warpAffine(kernel, M, (ksize, ksize))
            k_sum = np.sum(kernel)
            if k_sum > 0:
                kernel /= k_sum

        return cv2.filter2D(bgr_image, -1, kernel)

    def add_sensor_noise(self, bgr_image: np.ndarray) -> np.ndarray:
        """Adds Gaussian shot noise and JPEG compression artifacts."""
        sigma = random.uniform(4.0, 14.0)
        gauss = np.random.normal(0, sigma, bgr_image.shape).astype(np.int16)
        noisy = np.clip(bgr_image.astype(np.int16) + gauss, 0, 255).astype(np.uint8)

        # JPEG compression artifact simulation
        quality = random.randint(45, 80)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, encimg = cv2.imencode('.jpg', noisy, encode_param)
        return cv2.imdecode(encimg, cv2.IMREAD_COLOR)
