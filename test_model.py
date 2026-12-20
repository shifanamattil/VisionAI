from backend.model_loader import load_model

print("Starting model test...")

model, processor, device = load_model()

print("\nModel verification successful!")

print("Device:", device)

print("Model type:", type(model))

print("Processor type:", type(processor))