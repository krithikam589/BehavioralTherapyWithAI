import asyncio
import os
import shutil
import sys
import tarfile
import replicate
from pathlib import Path
import requests
from dotenv import load_dotenv

# Force Python to recognize the folder this script lives in as a module directory
# This fixes the "ModuleNotFoundError" regardless of where you run the script from
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Import your custom R2 Uploader safely
from storage.r2_uploader import R2Uploader

# Load credentials from .env
load_dotenv()

REPLICATE_API_TOKEN = os.getenv("REPLICATE_API_TOKEN")
REPLICATE_USERNAME = os.getenv("REPLICATE_USERNAME")

async def train_and_upload_tensor_to_r2(dataset_zip_url: str, trigger_word: str, model_container: str):

    destination_string = f"{REPLICATE_USERNAME}/{model_container}"
    temp_tar = "downloaded_weights.tar"
    print(f"🚀 Initializing training on Replicate...")
    print(f"📦 Source Data: {dataset_zip_url[:50]}...")
    print(f"🎯 Destination: {destination_string}")

    # 1. Defensive Model Initialization
    try:
        replicate.models.get(destination_string)
    except Exception as e:
        error_msg = str(e).lower()
        if "404" in error_msg or "not found" in error_msg:
            print(f"⚠️ Destination model not found. Programmatically creating private model: '{destination_string}'...")
            try:
                replicate.models.create(
                    owner=REPLICATE_USERNAME,
                    name=model_container,
                    visibility="private",
                    hardware="gpu-t4"
                )
                print("✅ Empty model container created successfully.")
            except Exception as creation_error:
                print(f"❌ Failed to create model container. Check permissions: {creation_error}")
                return
        else:
            raise e

    # 2. Dynamically Resolve the Latest Trainer Version Hash
    try:
        print("🔍 Resolving latest FLUX trainer version...")
        trainer_namespace = "ostris/flux-dev-lora-trainer"
        trainer_model = replicate.models.get(trainer_namespace)
        latest_version_hash = trainer_model.latest_version.id

        # Construct the exact owner/name:hash string required by the SDK
        fully_qualified_version = f"{trainer_namespace}:{latest_version_hash}"

        print(f"✅ Found active trainer version: {fully_qualified_version[:45]}...")
    except Exception as e:
        print(f"❌ Failed to fetch trainer model from Replicate: {e}")
        return

    # 3. Execute the Training Run (Strict Version Routing)
    try:
        training = replicate.trainings.create(
            version=fully_qualified_version,  # Using the exact hash instead of the 'model=' shortcut
            input={
                "input_images": dataset_zip_url,
                "trigger_word": trigger_word,

                # --- OPTIMAL CHARACTER TRAINING PARAMETERS ---
                "steps": 1500,  # Perfect balance for 15-30 images to avoid overfitting
                "learning_rate": 4e-4,  # The undisputed gold standard for FLUX Unet training
                "batch_size": 1,  # Keeps VRAM requirements low and stable
                "resolution": "512,768,1024",  # Multi-aspect bucketing ensures diverse angles

                # --- EXPLICIT RANK & OPTIMIZER SETTINGS ---
                "lora_rank": 16,  # The bottleneck size. 16 ensures flexibility and a small file size.
                "optimizer": "adamw8bit",  # Highly memory-efficient optimizer

                # Note: The ostris trainer automatically scales Alpha to match Rank or uses fixed scaling,
                # so we do not need to manually pass lora_alpha unless we are overriding their smart defaults.
            },
            destination=destination_string
        )
        print(f"\n✅ Training successfully started!")
        print(f"🔗 Monitor progress here: https://replicate.com/p/{training.id}")

        # --- NEW PIPELINE: Wait, Download, Extract, and Upload to R2 ---
        print("\n⏳ Waiting for training to complete (this will take ~15-25 minutes)...")

        # Non-blocking async poll loop
        while training.status in ["starting", "processing"]:
            await asyncio.sleep(30)  # Let the event loop breathe for 30 seconds

            # Fetch status updates in a background thread
            await asyncio.to_thread(training.reload)
            print(f"   [{training.status.upper()}] - Still working...")

        if training.status == "succeeded":
            print(f"\n🎉 Training Succeeded!")

            output_url = training.output
            if not output_url:
                print("❌ No output URL provided by Replicate.")
                return

            print(f"📥 Downloading weights from Replicate...")

            url_string = output_url if isinstance(output_url, str) else output_url.get("weights")

            # Run the heavy HTTP download in a background thread so it doesn't freeze the app
            response = await asyncio.to_thread(requests.get, url_string, stream=True)
            response.raise_for_status()


            with open(temp_tar, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            print(f"📦 Extracting the .safetensors file from the archive...")
            extracted_lora_path = None

            if tarfile.is_tarfile(temp_tar):
                with tarfile.open(temp_tar) as tar:
                    tar.extractall(path="temp_lora_output")

                    # Dig through the extracted files to find the raw LoRA weight file
                    for file in Path("temp_lora_output").rglob("*.safetensors"):
                        extracted_lora_path = file
                        break

            if extracted_lora_path and extracted_lora_path.exists():
                print(f"☁️ Passing {extracted_lora_path.name} to Cloudflare R2...")

                uploader = R2Uploader()

                # Push the boto3 S3 multipart upload into a background thread
                final_r2_path = await asyncio.to_thread(
                    uploader.upload_lora,
                    local_file_path=str(extracted_lora_path),
                    custom_name=f"{model_container}_flux_v1.safetensors"
                )
                print(f"\n✅ FULL PIPELINE COMPLETE! Your LoRA is ready for inference on R2 at: {final_r2_path}")
            else:
                print("❌ Failed to locate a .safetensors file in the output.")
        else:
            print(f"\n❌ Training failed or was canceled. Status: {training.status}")
        if training.error:
            print(f"   Error Details: {training.error}")
    except Exception as e:
        print(f"\n❌ Replicate API Error during training execution: {e}")
    finally:
        # Clean up the local hard drive so we don't waste space
        if os.path.exists(current_dir / temp_tar):
            shutil.rmtree(current_dir / temp_tar)


async def recover_completed_training_to_r2(training_id: str, model_container: str):
    """
    [Certain] Fetches an already-succeeded Replicate training job by ID,
    downloads the generated weights archive, extracts the .safetensors file,
    and uploads it to Cloudflare R2.
    """
    temp_tar = Path(f"recovered_{training_id}.tar")
    extract_dir = Path("temp_lora_output")
    print(f"🔍 Fetching completed training run: '{training_id}'...")

    try:
        training = await asyncio.to_thread(replicate.trainings.get, training_id)
        print(f"📊 Training Status: {training.status.upper()}")

        if training.status != "succeeded":
            print(f"❌ Training is not in 'succeeded' state. Current status: {training.status}")
            return

        # Correctly resolve the output weight URL from Replicate
        output = training.output
        url_string = None

        if isinstance(output, dict):
            url_string = output.get("weights") or output.get("version")
        elif isinstance(output, str):
            url_string = output
        elif hasattr(output, "url"):
            url_string = output.url

        if not url_string:
            # Fallback: Query model version directly if output object structure varies
            print("⚠️ Resolving weights via destination model version output...")
            model_ref = f"{os.getenv('REPLICATE_USERNAME')}/{model_container}"
            model = await asyncio.to_thread(replicate.models.get, model_ref)
            if model.latest_version and model.latest_version.openapi_schema:
                url_string = model.latest_version.id

        print(f"📥 Resolving download stream from: {url_string}")

        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)

        # Download weight payload in background thread
        def download_file(url, target_path):
            with requests.get(url, stream=True) as r:
                r.raise_for_status()
                with open(target_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)

        print("⬇️ Downloading weight archive...")
        await asyncio.to_thread(download_file, str(url_string), temp_tar)

        print("📦 Extracting .safetensors payload...")
        extracted_lora_path = None

        if tarfile.is_tarfile(temp_tar):
            with tarfile.open(temp_tar) as tar:
                tar.extractall(path=extract_dir)
                for file in extract_dir.rglob("*.safetensors"):
                    extracted_lora_path = file
                    break

        if extracted_lora_path and extracted_lora_path.exists():
            print(f"☁️ Uploading {extracted_lora_path.name} to Cloudflare R2...")
            uploader = R2Uploader()

            custom_filename = f"{model_container}_v1.safetensors"
            final_r2_path = await asyncio.to_thread(
                uploader.upload_lora,
                local_file_path=str(extracted_lora_path),
                custom_name=custom_filename
            )
            print(f"\n🎉 RECOVERY COMPLETE!")
            print(f"🔗 Permanent R2 Weight URL: {final_r2_path}")
        else:
            print("❌ Failed to locate a valid .safetensors file in the downloaded archive.")

    except Exception as e:
        print(f"❌ Recovery failed: {e}")
    finally:
        # Cleanup temporary disk artifacts
        if 'temp_tar' in locals() and temp_tar.exists():
            os.remove(temp_tar)
        if 'extract_dir' in locals() and extract_dir.exists():
            shutil.rmtree(extract_dir)

def train(trigger_text: str):
    # Configuration
    r2_uploader = R2Uploader()
    target_r2_folder = f"{character_name}-images/"  # The folder where your images and captions live
    temp_local_dir = "./temp_dataset"
    zip_name = f"{character_name}_training_data"
    try:
        #Step 1: Pull everything down
        r2_uploader.download_folder_from_r2(target_r2_folder, temp_local_dir)

        #Step 2 & 3: Zip it up and push it to R2
        uploaded_zip_key = r2_uploader.zip_and_upload(temp_local_dir, zip_name)

        #Step 4: Get the secure Replicate URL
        replicate_ready_url = r2_uploader.get_presigned_lora_url (uploaded_zip_key)

        print("\n🎉 DATASET READY FOR TRAINING!")
        print("-" * 50)
        print("Pass this exact URL for Replicate's lora trainer to begin training:")
        print(f"\n{replicate_ready_url}\n")
        print("-" * 50)
        print("(Note: This URL will self-destruct in 60 minutes for security.)")

        #✅ CORRECT: You must boot up the async event loop to actually run the code
        asyncio.run(train_and_upload_tensor_to_r2(dataset_zip_url=replicate_ready_url, trigger_word=f"{trigger_text}", model_container=f"{character_name}-educational-lora-repl-v1"))

    finally:
        # Clean up the local hard drive so we don't waste space
        if os.path.exists(temp_local_dir):
            shutil.rmtree(temp_local_dir)
        if os.path.exists(f"{zip_name}.zip"):
            os.remove(f"{zip_name}.zip")

def recover_safetensor(training_id,model_container_name):

    asyncio.run(recover_completed_training_to_r2(training_id, model_container_name))

if __name__ == "__main__":
    character_name = 'milo'

    #### TRAINING ####
    # trigger_text = 'chrm1L0'
    # train()

    #### RECOVER ####
    # WHEN ::: IF TRAINING EXECUTION Method fails but the lora training in replicate shows "processing" ...
    # Insert your succeeded Replicate training ID from your console logs (e.g., "p1234abc5678")
    replicate_training_id = "yphg19m04nrmw0czzdt8kmb57g"
    replicate_model_container_name = f"{character_name}-educ-flux-lora-replicate"

    recover_safetensor(replicate_training_id,replicate_model_container_name)

