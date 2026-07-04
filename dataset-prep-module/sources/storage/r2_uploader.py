# %%
import os
import mimetypes
from pathlib import Path
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv
# %%
# Load environment variables from the .env file
load_dotenv()
# %%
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

    def generate_object_key(self, category: str, filename: str) -> str:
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

    def upload_image(self, local_file_path: str, category: str) -> bool:
        """
        Uploads a single local image to Cloudflare R2 under the specified category folder.
        """
        path_obj = Path(local_file_path)

        if not path_obj.exists() or not path_obj.is_file():
            print(f"❌ Error: Local file '{local_file_path}' does not exist.")
            return False

        # Build the destination 'folder' path inside R2
        object_key = self.generate_object_key(category, path_obj.name)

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

    def upload_folder(self, local_folder_path: str, target_folder_name: str = None) -> list:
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
# %%
    def upload_lora(self, local_file_path: str, custom_name: str = None) -> str:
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
# %%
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
    MODULE_BASE_DIR = Path(os.getcwd()).resolve().parent
    uploader.upload_folder(str(MODULE_BASE_DIR)+'/images/output/milo-images')
    uploader.upload_folder(str(MODULE_BASE_DIR)+'/images/output/ivy-images')
# %%
