import os
import time
import requests
import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv

from db.common_db_utils import CommonDBUtils
from storage.r2_uploader import R2Uploader

load_dotenv()

def process_leonardo_keyframes_to_video():
    """
    Fetches 'image_ready' keyframe URLs from PostgreSQL, constructs
    constrained I2V payloads, and executes non-destructive video generation.
    """
    if not DB_URI or not REPLICATE_API_TOKEN:
        raise ValueError("❌ Missing DATABASE_URL or REPLICATE_API_TOKEN in environment.")

    headers = {
        "Authorization": f"Bearer {REPLICATE_API_TOKEN}",
        "Content-Type": "application/json"
    }

    print("🗄️ Fetching keyframes ready for video animation...")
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
                  AND v.r2_minimax_video_url IS NULL;
            """)
            jobs = cursor.fetchall()

    if not jobs:
        print("📭 No keyframes awaiting video generation.")
        return

    print(f"🚀 Found {len(jobs)} video tasks to process.\n")

    for idx, job in enumerate(jobs, start=1):
        kf_id = job["keyframe_id"]
        slug = job["filename_slug"]
        image_url = job["r2_leonardo_keyframe_image_url"]
        raw_motion = job["motion_prompt"]

        # Enforce micro-motion constraints and style preservation
        constrained_motion_prompt = (
            f"{raw_motion} Static camera, zero camera movement. "
            f"Maintain exact 2D flat vector illustration style. No 3D rendering, no shading."
        )
        presigned_image_url = r2_uploader.generate_presigned_image_url(image_url,)

        print(f"[{idx}/{len(jobs)}] Queueing I2V for '{slug}'...")
        print(f"   🖼️ Anchor Image: {image_url[:60]}...")
        print(f"   🎬 Motion Prompt: {constrained_motion_prompt[:80]}...")

        # Payload explicitly constructed to disable auto-rewriting
        payload = {
            "version": "minimax/video-01",
            "input": {
                "prompt": constrained_motion_prompt,
                "first_frame_image": presigned_image_url,
                "prompt_optimizer": False  # CRITICAL: Prevents Minimax from injecting 3D/photorealistic keywords
            }
        }

        try:
            # Create prediction
            res = requests.post("https://api.replicate.com/v1/predictions", json=payload, headers=headers)
            res.raise_for_status()
            pred_data = res.json()
            pred_id = pred_data["id"]

            print(f"   ⏳ Job queued (ID: {pred_id}). Polling status...")

            # Poll for completion
            poll_url = f"https://api.replicate.com/v1/predictions/{pred_id}"
            video_output_url: str | None = None

            while True:
                time.sleep(10)
                poll_res = requests.get(poll_url, headers=headers)
                poll_res.raise_for_status()
                poll_status = poll_res.json()

                status = poll_status.get("status")
                if status == "succeeded":
                    video_output_url = poll_status.get("output")
                    break
                elif status in ["failed", "canceled"]:
                    print(f"   ❌ I2V generation failed: {poll_status.get('error')}")
                    break
                else:
                    print(f"   [PROCESSING] Status: {status}...")

            if video_output_url:
                print(f"   ✅ Video Generated: {video_output_url[:60]}...")
                # Here you would upload to R2 and update the DB row status to 'video_ready'
                with psycopg.connect(DB_URI, row_factory=dict_row) as conn:
                    with conn.cursor() as cursor:
                        cursor.execute("""
                                    UPDATE claro3l.videos 
                                    SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'video_ready'), 
                                        r2_minimax_video_url = %s 
                                    WHERE id = %s
                                """, (video_output_url, kf_id))
                        conn.commit()
        except Exception as e:
            print(f"   ❌ API Error on {slug}: {e}")
            with psycopg.connect(DB_URI, row_factory=dict_row) as conn:
                with conn.cursor() as cursor:
                    cursor.execute("""
                        UPDATE claro3l.keyframes 
                        SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'failed') 
                        WHERE id = %s
                    """, (kf_id,))
                    conn.commit()
        print("-" * 80)
        break

if __name__ == "__main__":
    DB_URI = CommonDBUtils().get_db_uri()
    r2_uploader = R2Uploader()
    REPLICATE_API_TOKEN = os.getenv("REPLICATE_API_TOKEN")
    process_leonardo_keyframes_to_video()