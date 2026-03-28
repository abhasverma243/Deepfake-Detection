# @title 🚀 Multi-Account Deepfake Generator
import os
import sys
import subprocess
import numpy as np
import random
from PIL import Image
from google.colab import drive

# ======================================================
# 👇 SETTINGS
# ======================================================

# ACCOUNT 1 par ye rakho:
START_INDEX = 2000          
IMAGES_TO_MAKE = 500   


# ======================================================

# 1. Mount Google Drive (Taaki data safe rahe)
print("📂 Google Drive Mount kar rahe hain...")
drive.mount('/content/drive')

# Folder path 
output_folder = "/content/drive/MyDrive/Deepfake_Dataset/Part_Folder"
os.makedirs(output_folder, exist_ok=True)

# 2. Installation (Quiet Mode)
print("⏳ Installing Libraries (Wait karo)...")
subprocess.check_call([sys.executable, "-m", "pip", "install", "diffusers", "transformers", "accelerate", "safetensors", "opencv-python", "--quiet"])

import torch
from diffusers import StableDiffusionPipeline

# 3. Custom Watermark Logic (Blue Pixel Trick)
class CustomWatermark:
    def encode(self, image_np):
        wm = image_np.copy()
        # Blue channel injection 
        wm[::10, ::10, 2] = np.where(wm[::10, ::10, 2] < 255, wm[::10, ::10, 2] + 1, wm[::10, ::10, 2])
        return wm

# 4. Model Load (GPU Optimized)
print("📥 Loading Stable Diffusion Model...")
device = "cuda" if torch.cuda.is_available() else "cpu"

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", 
    torch_dtype=torch.float16
)
pipe = pipe.to(device)

# Speed Boosters
pipe.safety_checker = None
pipe.requires_safety_checker = False
pipe.enable_attention_slicing()

encoder = CustomWatermark()

# 5. Prompts List
prompts = [
    "Futuristic cyberpunk city, neon lights, 8k, highly detailed",
    "Close up portrait of a cyborg, realistic skin, glowing eyes",
    "Serene landscape, mountains and lake, sunset, cinematic",
    "Cute robot playing in a futuristic garden, vibrant colors",
    "Astronaut walking on Mars, red dust, cinematic lighting",
    "Medieval fantasy castle, dragon in sky, oil painting style",
    "Magical forest with glowing mushrooms and fireflies",
    "Rainy street in Tokyo at night, reflections, realistic",
    "Still life of fresh fruit on a wooden table, classic art",
    "Concept car speeding on a highway, motion blur, futuristic"
]

# 6. Main Loop
end_index = START_INDEX + IMAGES_TO_MAKE
print(f"\n🚀 STARTING GENERATION: IDs {START_INDEX + 1} to {end_index}")
print(f"📂 Saving to Google Drive: {output_folder}")

for i in range(IMAGES_TO_MAKE):
    # Unique File Number Calculation
    current_id = START_INDEX + i + 1
    filename = f"{output_folder}/gen_{current_id:04d}.png"
    
    # Resume Logic (Skip if exists)
    if os.path.exists(filename):
        continue

    try:
        prompt = random.choice(prompts)
        
        image = pipe(prompt).images[0]
        
        # Watermark
        final_img = Image.fromarray(encoder.encode(np.array(image)))
        
        # Save
        final_img.save(filename)
        
        # Progress Bar
        if (i + 1) % 50 == 0:
            print(f"✅ Progress: {i + 1}/{IMAGES_TO_MAKE} images done (Last saved: gen_{current_id:04d}.png)")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        continue

print("🎉 BATCH COMPLETE!")
