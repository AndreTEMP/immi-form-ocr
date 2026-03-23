##################################################################################################
# Point of this file is to hold all the processing logic and dependencies related to loading files
##################################################################################################


from pathlib import Path
import cv2
import fitz  # pymupdf
import numpy as np


def loading_pipeline(path: Path) -> list[np.ndarray]:
    """
    Load a file (PDF or image) and return a list of OpenCV BGR images.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return pdf_to_images(path)
    elif suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        return load_image(path)
    else:
        raise ValueError(f"Unsupported file type: {path}")

def pdf_to_images(pdf_path: Path, dpi: int = 250) -> list[np.ndarray]:
    """
    Render each PDF page to an OpenCV BGR image.
    """
    doc = fitz.open(pdf_path)
    images = []
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        images.append(img)

    return images

def load_image(path: Path) -> list[np.ndarray]:
    """Load an image as OpenCV BGR."""
    img = [cv2.imread(str(path))]
    if img[0] is None:
        raise ValueError(f"Could not read image: {path}")
    return img
