import os
import asyncio
import requests
import replicate
import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv

from storage.r2_uploader import R2Uploader

load_dotenv()

DB_URI = os.getenv("DATABASE_URL")
# Use a robust I2V model endpoint (e.g., Minimax, Kling, or Luma on Replicate)
I2V_MODEL = "minimax/video-01"


async def process_ready_videos():
    """
    Phase 3: Fetches 'image_ready' rows, securely queues the video motion generation,
    polls Replicate, uploads the MP4 to R2, and marks 'video_ready'.
    """
    uploader = R2Uploader()
    # Concurrency limit of 1 to strictly prevent 429 API blocks on heavy video generation
    semaphore = asyncio.Semaphore(1)

    async def generate_motion(job, conn):
        async with semaphore:
            print(f"\n🎬 Starting video extrapolation for: {job['filename_slug']}")

            # MANDATORY: Hardcode the 2D vector negative prompt into the video API
            # to prevent the video model from making the 2D image photorealistic.
            video_prompt = f"{job['video_motion_prompt']}. Keep the 2D vector illustration style perfectly consistent. No 3D rendering."

            try:
                # 1. Create the prediction asynchronously (do NOT use replicate.run to avoid locking the thread for 5 mins)
                prediction = await asyncio.to_thread(
                    replicate.predictions.create,
                    version=I2V_MODEL,
                    input={
                        "prompt": video_prompt,
                        "first_frame_image": job['r2_image_url'],
                        "negative_prompt": "3d render, photorealistic, shading, gradients, realistic textures"
                    }
                )

                print(f"⏳ Polling Replicate for {job['filename_slug']} (Expected time: 2-5 minutes)...")

                # 2. Polling Loop
                while prediction.status not in ["succeeded", "failed", "canceled"]:
                    await asyncio.sleep(15)
                    await asyncio.to_thread(prediction.reload)
                    print(f"   [{prediction.status.upper()}] - Rendering {job['filename_slug']}...")

                if prediction.status == "succeeded":
                    mp4_url = prediction.output

                    # 3. Download MP4 and secure in R2
                    print(f"📥 Downloading MP4 for {job['filename_slug']}...")
                    response = await asyncio.to_thread(requests.get, mp4_url)
                    response.raise_for_status()

                    temp_path = f"temp_{job['filename_slug']}.mp4"
                    with open(temp_path, "wb") as f:
                        f.write(response.content)

                    r2_folder = f"stories/videos"
                    await asyncio.to_thread(uploader.upload_image, temp_path, r2_folder)
                    final_r2_url = f"https://your-public-r2-domain.com/{r2_folder}/{temp_path}"

                    # 4. Advance State Machine
                    async with conn.cursor() as cursor:
                        await cursor.execute("""
                            UPDATE story_prompts 
                            SET status = 'video_ready', r2_video_url = %s 
                            WHERE id = %s
                        """, (final_r2_url, job['id']))
                        await conn.commit()

                    os.remove(temp_path)
                    print(f"✅ Video sequence complete! State updated to 'video_ready' for {job['filename_slug']}")
                else:
                    raise RuntimeError(f"Video generation {prediction.status}: {prediction.error}")

            except Exception as e:
                print(f"❌ Video extraction failed for {job['filename_slug']}: {e}")
                async with conn.cursor() as cursor:
                    await cursor.execute("UPDATE story_prompts SET status = 'failed' WHERE id = %s", (job['id'],))
                    await conn.commit()

    async with await psycopg.AsyncConnection.connect(DB_URI, row_factory=dict_row) as conn:
        async with conn.cursor() as cursor:
            await cursor.execute("""
                SELECT id, filename_slug, r2_image_url, video_motion_prompt
                FROM story_prompts
                WHERE status = 'image_ready'
            """)
            ready_jobs = await cursor.fetchall()

            if not ready_jobs:
                print("📭 No images pending video generation.")
                return

            print(f"🚀 Found {len(ready_jobs)} images ready for motion. Firing sequence...")

            # Gather handles the tasks concurrently, but the semaphore inside generate_motion
            # guarantees only 1 video touches the Replicate API at a time.
            tasks = [generate_motion(job, conn) for job in ready_jobs]
            await asyncio.gather(*tasks)


if __name__ == "__main__":
    asyncio.run(process_ready_videos())