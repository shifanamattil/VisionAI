from PIL import ImageDraw, ImageFont


def draw_bounding_boxes(image, results):

    # Create a copy of the original image
    image = image.copy()

    draw = ImageDraw.Draw(image)

    # Extract detection results
    detections = results["<OD>"]

    boxes = detections["bboxes"]
    labels = detections["labels"]

    # Draw each bounding box
    for box, label in zip(boxes, labels):

        x1, y1, x2, y2 = box

        # Draw rectangle
        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=3
        )

        # Draw object label
        draw.text(
            (x1, y1 - 15),
            label,
            fill="red"
        )

    return image