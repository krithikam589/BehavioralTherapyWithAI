import os
import asyncio
import requests
import replicate
import psycopg
from psycopg.rows import dict_row
from pathlib import Path
from dotenv import load_dotenv

from prompt_assembler import PromptAssembler
from storage.r2_uploader import R2Uploader

load_dotenv()

DB_URI = os.getenv("DATABASE_URL")
FLUX_LORA_MODEL = "lucataco/flux-dev-lora:091495765fa5ef2725a175a57b276ec30dc9d39c22d30410f2ede68a3eab66b3"
LORA_WEIGHTS_URL = "https://your-r2-url.com/models/loras/milo_flux_v1.safetensors"


async def process_pending_images():
    """
    Phase 2: Fetches 'pending' rows, generates the FLUX image, uploads to R2,
    and advances the state machine to 'image_ready'.
    """
    uploader = R2Uploader()
    assembler = PromptAssembler(Path("db/educational_app_persistence.db"))

    async with await psycopg.AsyncConnection.connect(DB_URI, row_factory=dict_row) as conn:
        async with conn.cursor() as cursor:
            # 1. Fetch all pending frames
            await cursor.execute("""
                SELECT sp.id, sp.filename_slug, sp.image_prompt, sp.outfit_override, 
                       s.routine_name, c.character_name
                FROM story_prompts sp
                JOIN stories s ON sp.story_id = s.id
                -- Assuming you map characters to routines, or hardcode for now
                CROSS JOIN character_config c WHERE c.character_name = 'Milo'
                AND sp.status = 'pending'
            """)
            pending_jobs = await cursor.fetchall()

            if not pending_jobs:
                print("📭 No pending image jobs found.")
                return

            print(f"🚀 Found {len(pending_jobs)} pending image jobs. Processing...")

            for job in pending_jobs:
                print(f"\n🎨 Compiling prompt for: {job['filename_slug']}")

                # Assemble the strict 2D vector prompt
                payload = assembler.assemble_action_payload(
                    character_name=job['character_name'],
                    action_name=job['filename_slug'],  # Or extract from your image_prompt
                    outfit_override=job['outfit_override']
                )

                try:
                    # 2. Fire Replicate Generation
                    output = await asyncio.to_thread(
                        replicate.run,
                        FLUX_LORA_MODEL,
                        input={
                            "prompt": payload['prompt'],
                            "lora_weights": LORA_WEIGHTS_URL,
                            "lora_scale": 0.85,
                            "aspect_ratio": "16:9",
                            "output_format": "png",
                            "megapixels": "1"
                        }
                    )

                    image_url = output[0] if isinstance(output, list) else output

                    # 3. Download and Upload to R2
                    response = await asyncio.to_thread(requests.get, image_url)
                    response.raise_for_status()

                    temp_path = f"temp_{job['filename_slug']}.png"
                    with open(temp_path, "wb") as f:
                        f.write(response.content)

                    r2_folder = f"stories/{job['routine_name'].lower().replace(' ', '-')}/images"
                    await asyncio.to_thread(uploader.upload_image, temp_path, r2_folder)

                    # Assume R2 URL generation format based on your bucket
                    final_r2_url = f"https://your-public-r2-domain.com/{r2_folder}/{temp_path}"

                    # 4. Update Database State
                    await cursor.execute("""
                        UPDATE story_prompts 
                        SET status = 'image_ready', r2_image_url = %s 
                        WHERE id = %s
                    """, (final_r2_url, job['id']))
                    await conn.commit()

                    os.remove(temp_path)
                    print(f"✅ State updated to 'image_ready' for {job['filename_slug']}")

                except Exception as e:
                    print(f"❌ Failed to process image for {job['filename_slug']}: {e}")
                    await cursor.execute("UPDATE story_prompts SET status = 'failed' WHERE id = %s", (job['id'],))
                    await conn.commit()


if __name__ == "__main__":
    asyncio.run(process_pending_images())