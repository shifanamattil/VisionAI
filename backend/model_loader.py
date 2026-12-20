import torch

from transformers import (
    AutoProcessor,
    Florence2ForConditionalGeneration
)


MODEL_ID = "florence-community/Florence-2-base"


def load_model():

    print("Loading Florence-2 model...")

    # Select CPU because CUDA is unavailable
    device = "cpu"

    # Load the pretrained model
    model = Florence2ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        trust_remote_code=True
    )

    # Load the processor
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        trust_remote_code=True
    )

    # Move model to CPU
    model.to(device)

    model.eval()

    print("Florence-2 loaded successfully!")

    return model, processor, device