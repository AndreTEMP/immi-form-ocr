##################################################################################################
# Point of this file is to hold all the processing logic and dependencies related to preprocessing
##################################################################################################


from pathlib import Path
import cv2
import numpy as np

def preprocess_pipeline(img: np.ndarray) -> np.ndarray:
    """
    Light preprocessing for OCR on IDs and government cards:
    - keep color information
    - mild denoise
    - optional contrast boost
    """
    # Mild denoise while preserving edges
    denoised = cv2.bilateralFilter(img, 7, 50, 50)

    # Slight contrast improvement using CLAHE on luminance
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    enhanced = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    return enhanced
