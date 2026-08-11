import os
import time

import psycopg
import requests
from dotenv import load_dotenv
from psycopg.rows import dict_row

from db.common_db_utils import CommonDBUtils
from storage.r2_uploader import R2Uploader
from utility.utility_functions import get_project_root, extract_filename

load_dotenv()

PROJECT_ROOT = get_project_root()
DB_URI = CommonDBUtils().get_db_uri()
r2_uploader = R2Uploader()

LEONARDO_API_KEY = os.getenv("LEONARDO_API_KEY")
LEONARDO_BASE_URL = "https://cloud.leonardo.ai/api/rest/v1"
LEONARDO_V2_URL = "https://cloud.leonardo.ai/api/rest/v2/generations"

if not LEONARDO_API_KEY:
    raise ValueError("❌ Missing LEONARDO_API_KEY in environment variables.")

HEADERS = {
    "accept": "application/json",
    "content-type": "application/json",
    "authorization": f"Bearer {LEONARDO_API_KEY}"
}


def upload_keyframe_to_leonardo(presigned_image_url: str) -> str:
    """
    Downloads keyframe from R2 and posts it to Leonardo's init-image endpoint
    to obtain a valid image ID required for start_frame.
    """
    img_res = requests.get(presigned_image_url)
    img_res.raise_for_status()
    image_bytes = img_res.content

    # 1. Get presigned upload URL from Leonardo
    init_res = requests.post(
        f"{LEONARDO_BASE_URL}/init-image",
        json={"extension": "png"},
        headers=HEADERS
    )
    init_res.raise_for_status()
    upload_data = init_res.json()["uploadInitImage"]

    image_id = upload_data["id"]
    upload_url = upload_data["url"]
    fields = json.loads(upload_data["fields"]) if isinstance(upload_data["fields"], str) else upload_data["fields"]

    # 2. Upload binary payload to S3/Leonardo bucket
    files = {"file": image_bytes}
    s3_res = requests.post(upload_url, data=fields, files=files)
    s3_res.raise_for_status()

    return image_id


def process_keyframes_with_leonardo():
    """
    Processes pending keyframes via Leonardo.ai Hailuo 2.3 I2V endpoint.
    """
    print("🗄️ Querying database for keyframes awaiting motion generation...")
    with psycopg.connect(DB_URI, row_factory=dict_row) as conn:
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT 
                    k.id AS keyframe_id,
                    k.filename_slug,
                    k.r2_leonardo_keyframe_image_url,
                    v.id AS video_id,
                    v.motion_prompt
                FROM claro3l.keyframes k
                JOIN claro3l.videos v ON v.keyframe_id = k.id
                JOIN claro3l.job_statuses js ON k.status_id = js.id
                WHERE js.status_name = 'image_ready' 
                  AND v.r2_leonardo_video_url IS NULL;
            """)
            jobs = cursor.fetchall()

    if not jobs:
        print("📭 No keyframes awaiting video generation.")
        return

    print(f"🚀 Found {len(jobs)} video task(s) to process via Leonardo.ai Hailuo 2.3.\n")

    for idx, job in enumerate(jobs, start=1):
        kf_id = job["keyframe_id"]
        video_id = job["video_id"]
        slug = job["filename_slug"]
        raw_image_ref = job["r2_leonardo_keyframe_image_url"]
        image_file_name = extract_filename(raw_image_ref)
        raw_motion = job["motion_prompt"]
        r2_domain = r2_uploader.get_r2_domain()

        try:
            presigned_image_url = r2_uploader.generate_presigned_image_url(raw_image_ref)
            print(f"[{idx}/{len(jobs)}] Uploading anchor frame to Leonardo for '{image_file_name}'...")

            # Get Leonardo image ID for anchor frame
            init_image_id = upload_keyframe_to_leonardo(presigned_image_url)
        except Exception as e:
            print(f"   ❌ Failed to stage init-image on Leonardo for '{slug}': {e}")
            continue

        constrained_motion_prompt = (
            f"{raw_motion} Static camera, zero camera movement. "
            f"Maintain exact 2D flat vector illustration style. No 3D rendering."
        )

        payload = {
            "model": "hailuo-2_3",
            "public": False,
            "parameters": {
                "duration": 6,
                "prompt_enhance": "OFF",
                "quantity": 1,
                "prompt": constrained_motion_prompt,
                "width": 768,
                "height": 768,
                "audio": False,
                "guidances": {
                    "start_frame": [
                        {
                            "image": {
                                "id": init_image_id,
                                "type": "UPLOADED"
                            }
                        }
                    ]
                }
            }
        }

        try:
            print(f"   🎬 Dispatching Hailuo 2.3 I2V task...")
            gen_res = requests.post(LEONARDO_V2_URL, json=payload, headers=HEADERS)
            gen_res.raise_for_status()

            gen_data = gen_res.json()
            generation_id = gen_data.get("sdGenerationJob", {}).get("generationId")
            if not generation_id:
                raise RuntimeError(f"Missing generationId in response: {gen_data}")

            print(f"   ⏳ Generation queued (ID: {generation_id}). Polling status...")

            # Poll for completion
            poll_url = f"{LEONARDO_BASE_URL}/generations/{generation_id}"
            is_done = False
            video_download_url: str | None = None

            while not is_done:
                time.sleep(10)
                poll_res = requests.get(poll_url, headers=HEADERS)
                poll_res.raise_for_status()
                poll_data = poll_res.json().get("generations_by_pk", {})

                status = poll_data.get("status")
                if status == "COMPLETE":
                    generated_images = poll_data.get("generated_images", [])
                    if generated_images and "motionMP4URL" in generated_images[0]:
                        video_download_url = generated_images[0]["motionMP4URL"]
                    is_done = True
                elif status == "FAILED":
                    raise RuntimeError("Leonardo generation failed in cloud pipeline.")
                else:
                    print("   [PROCESSING] Rendering frames on Leonardo.ai...")

            if not video_download_url:
                raise ValueError("❌ Generation complete but no MP4 URL returned.")

            # Download MP4 payload
            mp4_res = requests.get(video_download_url)
            mp4_res.raise_for_status()

            temp_mp4_path = f"temp_{image_file_name}.mp4"
            with open(temp_mp4_path, "wb") as f:
                f.write(mp4_res.content)

            # Archive to R2
            r2_folder = "stories/videos"
            print(f"   ☁️ Uploading MP4 to Cloudflare R2 under '{r2_folder}/'...")
            r2_uploader.upload_image(temp_mp4_path, r2_folder)
            final_r2_video_url = f"{r2_domain}/{r2_folder}/{temp_mp4_path}"

            # Update DB State Machine
            with psycopg.connect(DB_URI) as update_conn:
                with update_conn.cursor() as update_cursor:
                    update_cursor.execute("""
                        UPDATE claro3l.videos 
                        SET r2_leonardo_video_url = %s 
                        WHERE id = %s;
                    """, (final_r2_video_url, video_id))

                    update_cursor.execute("""
                        UPDATE claro3l.keyframes 
                        SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'video_ready') 
                        WHERE id = %s;
                    """, (kf_id,))

                    update_conn.commit()

            if os.path.exists(temp_mp4_path):
                os.remove(temp_mp4_path)

            print(f"   ✅ Leonardo MP4 Successfully Uploaded & DB Advanced for '{image_file_name}'!")

        except Exception as e:
            print(f"   ❌ Leonardo I2V Execution Error on '{image_file_name}': {e}")
            with psycopg.connect(DB_URI) as fail_conn:
                with fail_conn.cursor() as fail_cursor:
                    fail_cursor.execute("""
                        UPDATE claro3l.keyframes 
                        SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'failed') 
                        WHERE id = %s;
                    """, (kf_id,))
                    fail_conn.commit()

        print("-" * 80)
        break


if __name__ == "__main__":
    import json

    process_keyframes_with_leonardo()