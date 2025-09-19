#this the main base model
import torch
from diffusers import DiffusionPipeline

# Check if a CUDA-enabled GPU is available and set the device
if torch.cuda.is_available():
    device = "cuda"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")
else:
    device = "cpu"
    print("CUDA is not available. Using CPU.")

# --- CORRECTED CODE ---
# Load the pre-trained diffusion pipeline without the 'variant' argument.
# The model's default weights (fp32) will be downloaded and then cast to fp16 in memory.
pipe = DiffusionPipeline.from_pretrained(
    "rupeshs/LCM-runwayml-stable-diffusion-v1-5",
    torch_dtype=torch.float16 # Cast the weights to half-precision
)
# --- END CORRECTION ---

# Move the pipeline to the selected device (GPU)
pipe.to(device)

# Define the prompt for image generation
prompt = "2D floor plan of a luxurious 95m² Art Deco apartment. North entrance. Living area with elegant furniture. Two bedrooms on South side. Master bedroom (SW) with lavish ensuite. Kitchen on West wall. Rich colors, geometric patterns, and glossy finishes. All dimensions annotated. Compass. Glamorous and sophisticated style."

# Generate the image
# The model will run on the GPU if it was successfully moved
image = pipe(prompt=prompt, num_inference_steps=8, guidance_scale=1.0).images[0]

# Save the generated image
image.save("CompactLuxuryFlat.png")


print("Image saved as CompactLuxuryFlat.png")
