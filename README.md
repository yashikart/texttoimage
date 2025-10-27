# Install (run once)
# !pip install diffusers transformers accelerate safetensors torch

from diffusers import AutoPipelineForText2Image
import torch

# ----- 1. Load Lightweight Fast Model -----
# SD-Turbo is much faster (single-step generation)
model_id = "stabilityai/sd-turbo"

pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=torch.float16)
pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")

# ----- 2. Generate Image from Text Prompt -----
prompt = "a futuristic city skyline at sunset, digital art"

# Generate with fewer inference steps = faster output
image = pipe(prompt, num_inference_steps=1, guidance_scale=0.0).images[0]

# ----- 3. Show and Save -----
image.show()
image.save("fast_generated_image.png")
