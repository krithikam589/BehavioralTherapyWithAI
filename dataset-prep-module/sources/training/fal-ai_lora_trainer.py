import os
import asyncio
import shutil

import requests
import fal_client
from pathlib import Path
from dotenv import load_dotenv

# Import your custom R2 Uploader safely
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)
from storage.r2_uploader import R2Uploader

load_dotenv()

def handle_fal_queue_updates(update):
    """
    Callback function that Fal.ai uses to stream live training logs to the console
    via WebSockets, avoiding the need for manual while-loop polling.
    """
    if isinstance(update, fal_client.InProgress):
        if update.logs:
            for log in update.logs:
                print(f"   [FAL LOG]: {log['message']}")


async def train_and_upload_tensor_to_r2_fal(dataset_zip_url: str, trigger_word: str, model_container: str):
    """
    Executes a FLUX LoRA training job on Fal.ai, downloads the resulting
    .safetensors file, and uploads it to Cloudflare R2.
    """
    if not os.getenv("FAL_KEY"):
        print("❌ Missing FAL_KEY in .env file.")
        return

    print("🚀 Firing Fal.ai FLUX LoRA Trainer...")

    try:
        # 1. Execute the Training Run via Subscription
        # We push this into a background thread because fal_client.subscribe is blocking.
        # It handles all the queuing, waiting, and log streaming automatically.
        result = await asyncio.to_thread(
            fal_client.subscribe,
            "fal-ai/flux-lora-fast-training",
            arguments={
                "images_data_url": dataset_zip_url,
                "trigger_word": trigger_word,
                "steps": 1500,
                "learning_rate": 0.0004,
                "batch_size": 1
            },
            with_logs=True,
            on_queue_update=handle_fal_queue_updates
        )

        print(f"\n🎉 Fal.ai Training Succeeded!")

        # 2. Extract the LoRA URL
        # Fal returns a structured JSON payload containing direct URLs to the weights.
        lora_file_data = result.get("diffusers_lora_file")
        if not lora_file_data or "url" not in lora_file_data:
            print(f"❌ Fal.ai did not return a valid LoRA file URL. Full response: {result}")
            return

        output_url = lora_file_data["url"]
        print(f"📥 Downloading weights from Fal.ai...")

        # 3. Download the .safetensors file directly
        # Unlike Replicate, Fal doesn't bury the safetensors in a tar archive.
        # It gives you the raw file directly, saving us the extraction step.
        response = await asyncio.to_thread(requests.get, output_url, stream=True)
        response.raise_for_status()

        # Ensure temporary directory exists
        Path("temp_lora_output").mkdir(exist_ok=True)
        local_lora_path = Path("temp_lora_output") / f"{model_container}.safetensors"

        with open(local_lora_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        # 4. Upload to Cloudflare R2
        print(f"☁️ Passing {local_lora_path.name} to Cloudflare R2...")
        uploader = R2Uploader()

        final_r2_path = await asyncio.to_thread(
            uploader.upload_lora,
            local_file_path=str(local_lora_path),
            custom_name=f"{model_container}.safetensors"
        )

        if local_lora_path.exists():
            os.remove(local_lora_path)

        print(f"\n✅ FULL PIPELINE COMPLETE! Your LoRA is ready for inference on R2 at: {final_r2_path}")

    except Exception as e:
        print(f"\n❌ Fal.ai API Error during training execution: {e}")


if __name__ == "__main__":
    # Configuration
    r2_uploader: R2Uploader = R2Uploader()
    character_name = 'milo'
    trigger_text= 'chrm1L0'
    target_r2_folder = f"{character_name}-images/"  # The folder where your images and captions live
    temp_local_dir = "./temp_dataset"
    zip_name = f"{character_name}_training_data"

    try:
        # Step 1: Pull everything down
        r2_uploader.download_folder_from_r2(target_r2_folder, temp_local_dir)

        # Step 2 & 3: Zip it up and push it to R2
        uploaded_zip_key = r2_uploader.zip_and_upload(temp_local_dir, zip_name)

        # Step 4: Get the secure Fal.ai URL
        fal_ai_ready_url = r2_uploader.get_presigned_lora_url(uploaded_zip_key)

        print("\n🎉 DATASET READY FOR TRAINING!")
        print("-" * 50)
        print("Pass this exact URL for Fal.ai's lora trainer to begin training:")
        print(f"\n{fal_ai_ready_url}\n")
        print("-" * 50)
        print("(Note: This URL will self-destruct in 60 minutes for security.)")

        # ✅ CORRECT: You must boot up the async event loop to actually run the code
        asyncio.run(train_and_upload_tensor_to_r2_fal(dataset_zip_url=fal_ai_ready_url, trigger_word=f"{trigger_text}", model_container=f"{character_name}-edu-flux-fal-lora-v1"))

    finally:
        # Clean up the local hard drive so we don't waste space
        if os.path.exists(temp_local_dir):
            shutil.rmtree(temp_local_dir)
        if os.path.exists(f"{zip_name}.zip"):
            os.remove(f"{zip_name}.zip")