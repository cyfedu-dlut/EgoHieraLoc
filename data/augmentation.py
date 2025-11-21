import numpy as np
from PIL import Image, ImageEnhance
import cv2


def get_augmentation(config):
    """
    Get augmentation pipeline from config
    
    Args:
        config: Augmentation configuration dictionary
    
    Returns:
        augmentation: Augmentation configuration
    """
    if not config or not config.get('enabled', False):
        return None
    
    return config


def apply_rotation(image, angle_range):
    """Apply random rotation"""
    angle = np.random.uniform(angle_range[0], angle_range[1])
    
    if isinstance(image, Image.Image):
        return image.rotate(angle, resample=Image.BILINEAR)
    elif isinstance(image, np.ndarray):
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (w, h))
    else:
        return image


def apply_brightness(image, brightness_range):
    """Apply random brightness adjustment"""
    factor = np.random.uniform(brightness_range[0], brightness_range[1])
    
    if isinstance(image, Image.Image):
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(factor)
    elif isinstance(image, np.ndarray):
        image_float = image.astype(np.float32)
        image_float = np.clip(image_float * factor, 0, 255)
        return image_float.astype(np.uint8)
    else:
        return image


def apply_horizontal_flip(image):
    """Apply horizontal flip"""
    if isinstance(image, Image.Image):
        return image.transpose(Image.FLIP_LEFT_RIGHT)
    elif isinstance(image, np.ndarray):
        return np.fliplr(image)
    else:
        return image


def apply_random_crop(image, crop_ratio=(0.8, 1.0)):
    """Apply random crop"""
    if isinstance(image, Image.Image):
        w, h = image.size
    elif isinstance(image, np.ndarray):
        h, w = image.shape[:2]
    else:
        return image
    
    ratio = np.random.uniform(crop_ratio[0], crop_ratio[1])
    new_w = int(w * ratio)
    new_h = int(h * ratio)
    
    left = np.random.randint(0, w - new_w + 1)
    top = np.random.randint(0, h - new_h + 1)
    
    if isinstance(image, Image.Image):
        return image.crop((left, top, left + new_w, top + new_h))
    else:
        return image[top:top+new_h, left:left+new_w]