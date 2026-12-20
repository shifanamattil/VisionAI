from PIL import Image

from backend.model_loader import load_model
from backend.vision_engine import detect_objects


# Load the pretrained model
model, processor, device = load_model()


# Load the image
image = Image.open("assets/car.jpg").convert("RGB")


# Perform object detection
results = detect_objects(model, processor, image)


# Display results
print("\nDetection Results:")
print(results)