from PIL import Image

from backend.model_loader import load_model
from backend.vision_engine import run_vision_task


# Load model
model, processor, device = load_model()


# Load image
image = Image.open("assets/car.jpg").convert("RGB")


# TASK 1: OCR
print("\n========== OCR RESULTS ==========")

ocr_results = run_vision_task(
    model,
    processor,
    image,
    "<OCR>"
)

print(ocr_results)


# TASK 2: IMAGE CAPTIONING
print("\n========== CAPTION RESULTS ==========")

caption_results = run_vision_task(
    model,
    processor,
    image,
    "<CAPTION>"
)

print(caption_results)