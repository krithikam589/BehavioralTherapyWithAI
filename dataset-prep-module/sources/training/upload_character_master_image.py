import requests
import json
import os
from dotenv import load_dotenv

# ================= Configuration =================
# Load API key from .env file
load_dotenv()
API_KEY = os.getenv("LEONARDO_API_KEY")
IMAGE_PATH = "../../images/input/curated/heroine_girl_1_base.png"  # The clean asset you extracted earlier

HEADERS = {
    "accept": "application/json",
    "content-type": "application/json",
    "authorization": f"Bearer {API_KEY}"
}
# =================================================

def upload_local_asset_to_leonardo(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Missing master asset: {filepath}")

    print(f"Step 1: Requesting secure upload URL for {filepath}...")
    
    # 1. Request Presigned URL from Leonardo
    init_url = "https://cloud.leonardo.ai/api/rest/v1/init-image"
    ext = os.path.splitext(filepath)[1][1:] # e.g., 'png' or 'jpg'
    
    payload = {"extension": ext}
    response = requests.post(init_url, json=payload, headers=HEADERS)
    
    if response.status_code != 200:
        raise Exception(f"Failed to get presigned URL. Error: {response.text}")
        
    data = response.json()
    upload_data = data.get('uploadInitImage')
    
    if not upload_data:
        raise Exception("API structure changed, 'uploadInitImage' key missing.")
        
    init_image_id = upload_data['id']
    fields = json.loads(upload_data['fields'])
    s3_upload_url = upload_data['url']
    
    print(f"Allocated Temporary ID: {init_image_id}")
    print("Step 2: Pushing local binary to cloud storage...")
    
    # 2. Push File Binary to AWS S3 Bucket
    with open(filepath, 'rb') as f:
        files = {'file': (os.path.basename(filepath), f)}
        # AWS requires the exact fields returned by Leonardo to authorize the transfer
        upload_res = requests.post(s3_upload_url, data=fields, files=files)
        
    # AWS returns 204 (No Content) upon a successful file upload
    if upload_res.status_code == 204:
        print("\n✅ Upload Complete! Asset is securely cached on Leonardo.")
        print("-" * 50)
        print(f"NEW INIT_IMAGE_ID: {init_image_id}")
        print("-" * 50)
        print("Update your lora_database.db character_configs table with this fresh ID.")
        return init_image_id
    else:
        raise Exception(f"Failed to push binary data. AWS responded: {upload_res.status_code} - {upload_res.text}")

if __name__ == "__main__":
    try:
        fresh_id = upload_local_asset_to_leonardo(IMAGE_PATH)
    except Exception as e:
        print(f"\n❌ Pipeline Halted: {e}")