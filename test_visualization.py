from PIL import Image

from backend.model_loader import load_model
from backend.vision_engine import run_vision_task
from utils.visualization import draw_bounding_boxes


# Step 1: Load model
model, processor, device = load_model()


# Step 2: Load image
image = Image.open("assets/car.jpg").convert("RGB")


# Step 3: Perform object detection
results = run_vision_task(
    model,
    processor,
    image,
    "<OD>"
)


# Step 4: Draw bounding boxes
output_image = draw_bounding_boxes(image, results)


# Step 5: Save output
output_image.save("assets/detected_car.jpg")


print("\nDetection visualisation completed!")
print("Saved image: assets/detected_car.jpg")