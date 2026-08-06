# %%
import os
import mimetypes
import shutil
from pathlib import Path
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv
# %%
# Load environment variables from the .env file
load_dotenv()
# %%
def generate_object_key(category: str, filename: str) -> str:
    """
    Constructs the 'folder' path for the object storage.
    Converts 'Routine: Dental Hygiene' into 'routine/dental-hygiene/filename.png'
    """
    if not category:
        return f"uncategorized/{filename}"

    # Clean the category string to be URL and folder friendly
    # Example: 'Routine: Dental Hygiene' -> 'routine-dental-hygiene'
    clean_category = category.replace(":", "").strip().lower()
    clean_category = clean_category.replace(" ", "-")

    # Split by dashes and reconstruct as a path if desired,
    # or just use the clean category as the primary folder.
    return f"{clean_category}/{filename}"


class R2Uploader:
    def __init__(self):
        """
        Initializes the S3 client configured specifically for Cloudflare R2.
        Pulls secure credentials directly from environment variables.
        """
        self.account_id = os.getenv("R2_ACCOUNT_ID")
        self.access_key = os.getenv("R2_ACCESS_KEY")
        self.secret_key = os.getenv("R2_SECRET_KEY")
        self.bucket_name = os.getenv("R2_BUCKET_NAME")

        if not all([self.account_id, self.access_key, self.secret_key, self.bucket_name]):
            raise ValueError("❌ Missing R2 credentials. Please check your .env file.")

        # R2 requires the endpoint URL to be explicitly set to your Cloudflare account routing
        endpoint_url = f"https://{self.account_id}.r2.cloudflarestorage.com"

        self.s3_client = boto3.client(
            service_name="s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key,
            region_name="auto" # Cloudflare R2 uses 'auto' for regional routing
        )
    def get_r2_domain(self) -> str:
        return f"https://{self.account_id}.r2.cloudflarestorage.com/{self.bucket_name}"

    def get_presigned_lora_url(self,object_key: str, expiration: int = 3600) -> str:
        """
        Generates a secure, temporary URL so Replicate/Fal.ai can download your LoRA
        from a private R2 bucket without exposing your security credentials.
        """

        return self.s3_client.generate_presigned_url(
            ClientMethod='get_object',
            Params={
                'Bucket': self.bucket_name,
                'Key': object_key
            },
            ExpiresIn=expiration
        )

    def zip_and_upload(self, local_dir: str, zip_filename: str) -> str:
        """Zips the local dataset and uploads it back to R2."""
        zip_path = f"{zip_filename}.zip"

        print(f"📦 Zipping dataset into {zip_path}...")
        # shutil.make_archive automatically handles zipping an entire directory
        shutil.make_archive(zip_filename, 'zip', local_dir)

        print("☁️ Uploading zip file back to R2...")
        r2_zip_key = f"datasets/{zip_path}"  # Saving it in a neat 'datasets' folder

        self.s3_client.upload_file(
            Filename=zip_path,
            Bucket=self.bucket_name,
            Key=r2_zip_key
        )

        print("✅ Zip uploaded successfully!")
        return r2_zip_key

    def download_folder_from_r2(self,prefix: str, local_dir: str):
        """Downloads all images and .txt captions from a specific R2 folder."""
        print(f"📥 Downloading dataset from R2: '{prefix}'...")
        Path(local_dir).mkdir(parents=True, exist_ok=True)

        paginator = self.s3_client.get_paginator('list_objects_v2')
        pages = paginator.paginate(Bucket=self.bucket_name, Prefix=prefix)

        downloaded_count = 0
        for page in pages:
            if 'Contents' not in page:
                continue

            for obj in page['Contents']:
                file_key = obj['Key']
                # Only download our images and caption files
                if file_key.endswith(('.png', '.jpg', '.jpeg', '.webp', '.txt')):
                    # Extract just the filename so we don't recreate the whole folder tree locally
                    filename: str = os.path.basename(file_key)
                    if not filename:
                        continue  # Skip directory markers

                    local_file_path = os.path.join(local_dir, filename)
                    self.s3_client.download_file(self.bucket_name, file_key, local_file_path)
                    downloaded_count += 1

        print(f"✅ Downloaded {downloaded_count} files to local temporary folder.")

    def upload_image(self, local_file_path: str, category: str) -> bool:
        """
        Uploads a single local image to Cloudflare R2 under the specified category folder.
        """
        path_obj = Path(local_file_path)

        if not path_obj.exists() or not path_obj.is_file():
            print(f"❌ Error: Local file '{local_file_path}' does not exist.")
            return False

        # Build the destination 'folder' path inside R2
        object_key = generate_object_key(category, path_obj.name)

        # Dynamically determine if this is a PNG, JPEG, etc. so browsers render it correctly
        content_type, _ = mimetypes.guess_type(local_file_path)
        if content_type is None:
            content_type = "application/octet-stream"

        print(f"🚀 Uploading '{path_obj.name}' to R2 path: '{object_key}'...")

        try:
            self.s3_client.upload_file(
                Filename=local_file_path,
                Bucket=self.bucket_name,
                Key=object_key,
                ExtraArgs={"ContentType": content_type}
            )
            print(f"✅ Successfully uploaded: {object_key}")
            return True

        except ClientError as e:
            print(f"❌ R2 Upload Failed for '{path_obj.name}': {e}")
            return False
        except Exception as e:
            print(f"❌ Unexpected error uploading '{path_obj.name}': {e}")
            return False

    def upload_folder(self, local_folder_path: str, target_folder_name: str = '') -> list:
        """
        Uploads an entire directory of images to R2.
        If target_folder_name is not provided, it maps identically to the local folder's name.
        """
        folder_obj = Path(local_folder_path)

        if not folder_obj.exists() or not folder_obj.is_dir():
            print(f"❌ Error: Local folder '{local_folder_path}' does not exist or is not a directory.")
            return []

        # Default to the local folder's name if no target is specified
        bucket_prefix = target_folder_name or folder_obj.name
        uploaded_keys = []

        print(f"📁 Starting batch upload for folder: '{folder_obj.name}' -> R2: '{bucket_prefix}/'")

        # Recursively iterate through all files in the directory
        for file_path in folder_obj.rglob('*'):
            # Filter strictly for images to avoid uploading system files like .DS_Store
            if file_path.is_file() and file_path.suffix.lower() in ['.png', '.jpg', '.jpeg', '.webp', '.gif']:

                # Calculate the relative path to maintain any nested subfolders
                # .as_posix() forces forward slashes, which S3/R2 requires, even on Windows
                relative_path = file_path.relative_to(folder_obj).as_posix()

                # Construct the exact path in the R2 bucket
                object_key = f"{bucket_prefix}/{relative_path}"

                content_type, _ = mimetypes.guess_type(str(file_path))
                if content_type is None:
                    content_type = "application/octet-stream"

                print(f"  🚀 Uploading '{file_path.name}' -> '{object_key}'...")

                try:
                    self.s3_client.upload_file(
                        Filename=str(file_path),
                        Bucket=self.bucket_name,
                        Key=object_key,
                        ExtraArgs={"ContentType": content_type}
                    )
                    uploaded_keys.append(object_key)
                except Exception as e:
                    print(f"  ❌ Failed to upload '{file_path.name}': {e}")

        print(f"✅ Batch upload complete. Successfully uploaded {len(uploaded_keys)} files to '{bucket_prefix}/'.")
        return uploaded_keys

    def upload_lora(self, local_file_path: str, custom_name: str = '') -> str:
        """
        Uploads a trained .safetensors LoRA file to R2.
        Places it in a dedicated 'models/loras/' directory for clean organization.
        """
        path_obj = Path(local_file_path)

        if not path_obj.exists() or not path_obj.is_file():
            print(f"❌ Error: LoRA file '{local_file_path}' does not exist.")
            return ""

        # Default to the file's original name, or override with custom_name
        filename = custom_name if custom_name else path_obj.name
        if custom_name and not custom_name.endswith(path_obj.suffix):
            filename += path_obj.suffix

        # Organize into a dedicated subfolder
        object_key = f"models/loras/{filename}"

        print(f"🚀 Uploading LoRA '{path_obj.name}' to R2 path: '{object_key}'...")
        print("   (This might take a moment. Boto3 is handling multipart chunking automatically...)")

        try:
            self.s3_client.upload_file(
                Filename=str(local_file_path),
                Bucket=self.bucket_name,
                Key=object_key,
                # Enforce raw binary stream for model weight files
                ExtraArgs={"ContentType": "application/octet-stream"}
            )
            print(f"✅ LoRA successfully uploaded: {object_key}")
            return object_key

        except Exception as e:
            print(f"❌ R2 LoRA Upload Failed: {e}")
            return ""

    def generate_presigned_image_url(self, image_url_or_key: str, expiration_seconds: int = 3600) -> str:
        """
        Extracts the object key and generates an authenticated, temporary GET URL
        so third-party APIs can download private R2 assets without throwing 400 errors.
        """
        # If already a full http link, strip domain structure to extract the raw key
        if "cloudflarestorage.com" in image_url_or_key or "http" in image_url_or_key:
            # Extract everything after the bucket name or domain
            parts = image_url_or_key.split("/")
            if self.bucket_name in parts and self.bucket_name is not None:
                bucket_idx = parts.index(self.bucket_name)
                object_key = "/".join(parts[bucket_idx + 1:])
            else:
                object_key = "/".join(parts[3:]) # Fallback path extraction
        else:
            object_key = image_url_or_key.lstrip("/")

        # Strip query parameters if present
        object_key = object_key.split("?")[0]

        return self.s3_client.generate_presigned_url(
            ClientMethod='get_object',
            Params={
                'Bucket': self.bucket_name,
                'Key': object_key
            },
            ExpiresIn=expiration_seconds
        )

if __name__ == "__main__":
    # To run this standalone, ensure your .env file is configured.
    uploader = R2Uploader()

    # Simulating the output from your fuzzy matcher script
    # mock_file = "images/output/milo-images/routine-dental-hygiene-milo-brushing.png"
    # mock_category = "Routine: Dental Hygiene"

    # Create a dummy file for the test to work if it doesn't exist
    # Path ("images/output/milo-images").mkdir(parents=True, exist_ok=True)
    # Path(mock_file).touch()

    # uploader.upload_image(mock_file, mock_category)

    # Folder Upload of the trainind dataset of images
    #MODULE_BASE_DIR = Path(os.getcwd()).resolve().parent
    #uploader.upload_folder(str(MODULE_BASE_DIR) + '/images/output/milo-images')
    #uploader.upload_folder(str(MODULE_BASE_DIR) + '/images/output/ivy-images')

