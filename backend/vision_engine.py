import torch


def run_vision_task(model, processor, image, task_prompt):

    print(f"Running task: {task_prompt}")

    # Prepare inputs
    inputs = processor(
        text=task_prompt,
        images=image,
        return_tensors="pt"
    )

    # Model inference
    with torch.inference_mode():

        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3
        )

    # Decode output
    generated_text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=False
    )[0]

    # Post-process
    results = processor.post_process_generation(
        generated_text,
        task=task_prompt,
        image_size=(image.width, image.height)
    )

    return results