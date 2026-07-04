import asyncio
import os
import shutil
import sys
import tarfile
import replicate
from pathlib import Path
import boto3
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

R2_ACCOUNT_ID = os.getenv("R2_ACCOUNT_ID")
R2_ACCESS_KEY = os.getenv("R2_ACCESS_KEY")
R2_SECRET_KEY = os.getenv("R2_SECRET_KEY")
R2_BUCKET_NAME = os.getenv("R2_BUCKET_NAME")
REPLICATE_API_TOKEN = os.getenv("REPLICATE_API_TOKEN")
REPLICATE_USERNAME = os.getenv("REPLICATE_USERNAME")

# Initialize the S3 client configured for Cloudflare R2
s3_client = boto3.client(
    service_name="s3",
    endpoint_url=f"https://{R2_ACCOUNT_ID}.r2.cloudflarestorage.com",
    aws_access_key_id=R2_ACCESS_KEY,
    aws_secret_access_key=R2_SECRET_KEY,
    region_name="auto"
)

async def train_and_upload_tensor_to_r2(dataset_zip_url: str, trigger_word: str, model_container: str):

    destination_string = f"{REPLICATE_USERNAME}/{model_container}"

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

    temp_tar = "downloaded_weights.tar"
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


def download_folder_from_r2(prefix: str, local_dir: str):
    """Downloads all images and .txt captions from a specific R2 folder."""
    print(f"📥 Downloading dataset from R2: '{prefix}'...")
    Path(local_dir).mkdir(parents=True, exist_ok=True)

    paginator = s3_client.get_paginator('list_objects_v2')
    pages = paginator.paginate(Bucket=R2_BUCKET_NAME, Prefix=prefix)

    downloaded_count = 0
    for page in pages:
        if 'Contents' not in page:
            continue

        for obj in page['Contents']:
            file_key = obj['Key']
            # Only download our images and caption files
            if file_key.endswith(('.png', '.jpg', '.jpeg', '.webp', '.txt')):
                # Extract just the filename so we don't recreate the whole folder tree locally
                filename = os.path.basename(file_key)
                if not filename:
                    continue  # Skip directory markers

                local_file_path = os.path.join(local_dir, filename)
                s3_client.download_file(R2_BUCKET_NAME, file_key, local_file_path)
                downloaded_count += 1

    print(f"✅ Downloaded {downloaded_count} files to local temporary folder.")

def zip_and_upload(local_dir: str, zip_filename: str) -> str:
    """Zips the local dataset and uploads it back to R2."""
    zip_path = f"{zip_filename}.zip"

    print(f"📦 Zipping dataset into {zip_path}...")
    # shutil.make_archive automatically handles zipping an entire directory
    shutil.make_archive(zip_filename, 'zip', local_dir)

    print("☁️ Uploading zip file back to R2...")
    r2_zip_key = f"datasets/{zip_path}"  # Saving it in a neat 'datasets' folder

    s3_client.upload_file(
        Filename=zip_path,
        Bucket=R2_BUCKET_NAME,
        Key=r2_zip_key
    )

    print("✅ Zip uploaded successfully!")
    return r2_zip_key

def generate_presigned_url(object_key: str, expiration_seconds: int = 3600) -> str:
    """
    Generates a secure, temporary URL that Replicate can use to download the dataset.
    Default expiration is 1 hour (3600 seconds), which is plenty of time for Replicate to grab it.
    """
    print("🔐 Generating secure presigned URL...")
    url = s3_client.generate_presigned_url(
        ClientMethod='get_object',
        Params={
            'Bucket': R2_BUCKET_NAME,
            'Key': object_key
        },
        ExpiresIn=expiration_seconds
    )
    return url

if __name__ == "__main__":
    # Configuration
    character_name = 'ivy'
    trigger_text= 'chr1Vy'
    target_r2_folder = f"{character_name}-images/"  # The folder where your images and captions live
    temp_local_dir = "./temp_dataset"
    zip_name = f"{character_name}_training_data"

    try:
        # Step 1: Pull everything down
        download_folder_from_r2(target_r2_folder, temp_local_dir)

        # Step 2 & 3: Zip it up and push it to R2
        uploaded_zip_key = zip_and_upload(temp_local_dir, zip_name)

        # Step 4: Get the secure Replicate URL
        replicate_ready_url = generate_presigned_url(uploaded_zip_key)

        print("\n🎉 DATASET READY FOR TRAINING!")
        print("-" * 50)
        print("Pass this exact URL for Replicate's lora trainer to begin training:")
        print(f"\n{replicate_ready_url}\n")
        print("-" * 50)
        print("(Note: This URL will self-destruct in 60 minutes for security.)")

        # ✅ CORRECT: You must boot up the async event loop to actually run the code
        asyncio.run(train_and_upload_tensor_to_r2(dataset_zip_url=replicate_ready_url, trigger_word=f"{trigger_text}", model_container=f"{character_name}-lora-model"))

    finally:
        # Clean up the local hard drive so we don't waste space
        if os.path.exists(temp_local_dir):
            shutil.rmtree(temp_local_dir)
        if os.path.exists(f"{zip_name}.zip"):
            os.remove(f"{zip_name}.zip")