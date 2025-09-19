import argparse
import torch
from diffusers import StableDiffusionPipeline
from peft import PeftModel

def main():
    parser = argparse.ArgumentParser(description="Generate images using a fine-tuned LoRA model")
    parser.add_argument("--prompt", type=str, required=True, help="Prompt for image generation")
    parser.add_argument("--lora_path", type=str, default="lora-floorplan-model", help="Path to LoRA weights")
    parser.add_argument("--model_path", type=str, default="runwayml/stable-diffusion-v1-5", help="Base model path")
    parser.add_argument("--num_images", type=int, default=1, help="Number of images to generate")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Output directory")
    
    args = parser.parse_args()
    
    # Load pipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        safety_checker=None
    ).to("cuda")
    
    # Load LoRA weights
    pipe.unet = PeftModel.from_pretrained(pipe.unet, args.lora_path)
    
    # Generate images
    for i in range(args.num_images):
        image = pipe(args.prompt).images[0]
        image.save(f"{args.output_dir}/output_{i}.png")
        print(f"Saved image {i+1}/{args.num_images}")

if __name__ == "__main__":
    main()