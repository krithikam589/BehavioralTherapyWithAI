import asyncio
import base64
import os

# Google Cloud Auth dependencies
import google.auth
import google.auth.transport.requests
import psycopg
import requests
from dotenv import load_dotenv
from psycopg.rows import dict_row

from db.common_db_utils import CommonDBUtils
from storage.r2_uploader import R2Uploader

load_dotenv()



# Vertex AI Veo Image-to-Video Endpoint
VEO_MODEL = "veo-2.0-generate"

async def process_ready_videos_veo(db_uri: str):
    """
    Phase 3: Fetches 'image_ready' rows from R2, encodes them for Google Cloud,
    authenticates via IAM, queues Veo generation, polls the LRO, and uploads the MP4 back to R2.
    """

    # Verify environment variable presence
    credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    project_id = os.getenv("GCP_PROJECT_ID")
    location = os.getenv("GCP_LOCATION", "us-central1")

    print(f"🔑 Keyfile Path: {credentials_path}")
    print(f"🆔 Project ID: {project_id}")

    try:
        # Explicitly initialize Vertex AI SDK
        aiplatform.init(project=project_id, location=location)
        credentials, default_project = default()
        print("✅ Successfully authenticated Service Account with Vertex AI!")
        print(f"   Service Account Email: {credentials.service_account_email}")
    except Exception as e:
        print(f"❌ Authentication Failed: {e}")

    if not GCP_PROJECT_ID:
        raise ValueError("❌ Missing GCP_PROJECT_ID. Veo requires a Google Cloud Project.")

    uploader = R2Uploader()
    semaphore = asyncio.Semaphore(1)

    async def generate_veo_motion(job, connection):
        async with semaphore:
            print(f"\n🎬 Starting Veo extrapolation for: {job['filename_slug']}")

            video_prompt = f"{job['motion_prompt']}. Keep the 2D vector illustration style perfectly consistent. No 3D rendering."

            try:
                # 1. Download image from R2 and Base64 encode it
                # (Vertex AI prefers Base64 or native Google Cloud Storage (gs://) URIs, not R2 URLs)
                print(f"📥 Fetching anchor frame from R2...")
                img_response = await asyncio.to_thread(requests.get, job['r2_leonardo_keyframe_image_url'])
                img_response.raise_for_status()
                encoded_image = base64.b64encode(img_response.content).decode('utf-8')

                # 2. Authenticate via Google Cloud IAM
                # This requires the GOOGLE_APPLICATION_CREDENTIALS env var pointing to your Service Account JSON
                credentials, _ = await asyncio.to_thread(google.auth.default)
                auth_req = google.auth.transport.requests.Request()
                await asyncio.to_thread(credentials.refresh, auth_req)
                access_token = credentials.token

                # 3. Construct Vertex AI Payload
                api_endpoint = f"https://{GCP_LOCATION}-aiplatform.googleapis.com/v1/projects/{GCP_PROJECT_ID}/locations/{GCP_LOCATION}/publishers/google/models/{VEO_MODEL}:predictLongRunning"

                headers = {
                    "Authorization": f"Bearer {access_token}",
                    "Content-Type": "application/json"
                }

                payload = {
                    "instances": [
                        {
                            "prompt": video_prompt,
                            "image": {
                                "bytesBase64Encoded": encoded_image
                            },
                            "negativePrompt": "3d render, photorealistic, shading, gradients, realistic textures"
                        }
                    ],
                    "parameters": {
                        "aspectRatio": "16:9",
                        "fps": 24,
                        "durationSeconds": 5
                    }
                }

                # 4. Fire the Long-Running Operation (LRO) request
                print(f"🚀 Queuing job in Google Vertex AI...")
                init_response = await asyncio.to_thread(requests.post, api_endpoint, headers=headers, json=payload)
                init_response.raise_for_status()
                operation_data = init_response.json()

                # Google returns an operation name representing the active task
                operation_name = operation_data.get("name")
                if not operation_name:
                    raise RuntimeError("❌ Failed to receive LRO name from Vertex AI.")

                operation_url = f"https://{GCP_LOCATION}-aiplatform.googleapis.com/v1/{operation_name}"

                print(f"⏳ Polling Vertex AI for {job['filename_slug']} (Expected time: 2-5 minutes)...")

                # 5. Polling Loop
                is_done = False
                while not is_done:
                    await asyncio.sleep(15)

                    # Refresh token just in case polling takes longer than token expiry (1 hour)
                    await asyncio.to_thread(credentials.refresh, auth_req)
                    headers["Authorization"] = f"Bearer {credentials.token}"

                    poll_response = await asyncio.to_thread(requests.get, operation_url, headers=headers)
                    poll_response.raise_for_status()
                    status_data = poll_response.json()

                    is_done = status_data.get("done", False)
                    if not is_done:
                        print(f"   [PROCESSING] - Rendering {job['filename_slug']}...")

                # 6. Process the completed operation
                if "error" in status_data:
                    raise RuntimeError(f"Vertex AI Error: {status_data['error']['message']}")

                # Veo typically returns the video as base64 bytes directly in the LRO response
                # (or a Cloud Storage URI if configured). We handle the base64 output here.
                try:
                    video_b64 = status_data["response"]["predictions"][0]["bytesBase64Encoded"]
                    video_bytes = base64.b64decode(video_b64)
                except KeyError:
                    raise RuntimeError("❌ Malformed response from Vertex AI: Missing video bytes.")

                temp_path = f"temp_{job['filename_slug']}.mp4"
                with open(temp_path, "wb") as f:
                    f.write(video_bytes)

                # 7. Secure back in Cloudflare R2
                print(f"☁️ Uploading Veo MP4 to R2...")
                r2_folder = f"stories/videos"
                await asyncio.to_thread(uploader.upload_image, temp_path, r2_folder)
                r2_domain = uploader.get_r2_domain()
                final_r2_url = f"{r2_domain}/{r2_folder}/{temp_path}"

                # 8. Advance State Machine
                async with connection.cursor() as cursor:
                    await cursor.execute("""
                        UPDATE story_prompts 
                        SET status = 'video_ready', r2_veo_video_url = %s 
                        WHERE id = %s
                    """, (final_r2_url, job['id']))
                    await connection.commit()

                os.remove(temp_path)
                print(f"✅ Video sequence complete! State updated to 'video_ready' for {job['filename_slug']}")

            except Exception as e:
                print(f"❌ Veo extraction failed for {job['filename_slug']}: {e}")
                async with connection.cursor() as cursor:
                    await cursor.execute("UPDATE story_prompts SET status = 'failed' WHERE id = %s", (job['id'],))
                    await connection.commit()

    async with await psycopg.AsyncConnection.connect(db_uri, row_factory=dict_row) as conn:
        async with conn.cursor() as cursr:
            await cursr.execute("""
                SELECT id, filename_slug, r2_leonardo_keyframe_image_url, motion_prompt
                FROM claro3l.videos
                WHERE status = 'image_ready'
            """)
            ready_jobs = await cursr.fetchall()

            if not ready_jobs:
                print("📭 No images pending video generation.")
                return

            print(f"🚀 Found {len(ready_jobs)} images ready for Veo motion. Firing sequence...")

            tasks = [generate_veo_motion(job, conn) for job in ready_jobs[:1]]
            await asyncio.gather(*tasks)


if __name__ == "__main__":
    GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
    GCP_LOCATION = os.getenv("GCP_LOCATION", "us-central1")  # Veo is typically restricted to specific regions
    DB_URI = CommonDBUtils().get_db_uri()
    # Ensure you have set GOOGLE_APPLICATION_CREDENTIALS=/path/to/your/service-account.json in your environment
    if not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        print("❌ Missing GOOGLE_APPLICATION_CREDENTIALS. You must authenticate with GCP.")
        exit(1)

    asyncio.run(process_ready_videos_veo(DB_URI))