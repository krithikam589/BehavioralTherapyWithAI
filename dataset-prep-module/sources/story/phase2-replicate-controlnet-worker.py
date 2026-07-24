import asyncio
import os
import sys
from pathlib import Path

import psycopg
import replicate
import requests
from psycopg.rows import dict_row

from db.common_db_utils import CommonDBUtils
from storage.r2_uploader import R2Uploader


async def generate_structural_dummy(action_description: str, filename: str) -> str | None:
    """
    Generates a cheap, fast reference pose using FLUX Schnell (no LoRA)
    and uploads it to R2 for the ControlNet to use later.
    """
    uploader = R2Uploader()

    # We strip out the specific character trigger and just use generic terms.
    # The goal is purely to get the arms, legs, and objects in the right place.
    generic_prompt = (
        f"A generic child {action_description}. "
        "Minimalist 2D flat vector illustration, pure solid white background, thick black outlines."
    )

    print(f"🚀 Generating fast structural dummy for: {filename}...")

    try:
        # We use FLUX Schnell here because it requires only 4 steps, making it
        # significantly cheaper and faster than FLUX Dev for structural references.
        output = await asyncio.to_thread(
            replicate.run,
            "black-forest-labs/flux-schnell",
            input={
                "prompt": generic_prompt,
                "num_outputs": 1,
                "aspect_ratio": "16:9",
                "output_format": "png"
            }
        )

        image_url = output[0] if isinstance(output, list) else output
        if not image_url:
            raise ValueError("No image URL returned from API.")

        print(f"📥 Downloading dummy image...")
        response = await asyncio.to_thread(requests.get, image_url)
        response.raise_for_status()

        output_dir = Path("temp_poses")
        output_dir.mkdir(exist_ok=True)
        local_filepath = output_dir / f"{filename}.png"

        with open(local_filepath, "wb") as f:
            f.write(response.content)

        print(f"☁️ Uploading dummy pose to R2 'poses/' directory...")
        r2_folder = "poses"

        # Upload using your existing architecture
        await asyncio.to_thread(
            uploader.upload_image,
            local_file_path=str(local_filepath),
            category=r2_folder
        )

        # Clean up local file
        if local_filepath.exists():
            os.remove(local_filepath)

        r2_domain = r2_uploader.get_r2_domain()
        final_r2_url = f"{r2_domain}/{r2_folder}/{filename}.png"
        print(f"✅ Structural dummy ready at: {final_r2_url}")

        return final_r2_url

    except Exception as e:
        print(f"❌ Dummy Generation Failed: {e}")
        return None

async def generate_controlnet_keyframe(
        prompt: str,
        control_image_url: str,
        r2_lora_key: str,
        output_filename: str
):
    """
    Executes a FLUX generation using a ControlNet to lock the pose,
    while simultaneously injecting the Milo LoRA to paint the identity.
    """
    uploader = R2Uploader()

    # 1. Generate secure signed URL for your LoRA
    secure_lora_url = uploader.s3_client.generate_presigned_url(
        ClientMethod='get_object',
        Params={'Bucket': uploader.bucket_name, 'Key': r2_lora_key},
        ExpiresIn=3600
    )

    print(f"🚀 Firing ControlNet + LoRA pipeline for {output_filename}...")

    try:
        # 2. Use a FLUX Depth ControlNet endpoint that accepts custom LoRAs.
        # Note: Endpoints on Replicate evolve rapidly. This targets a robust FLUX ControlNet implementation.
        output = await asyncio.to_thread(
            replicate.run,
            "lucataco/flux-dev-controlnet:1b5c4644a4966c4c017ce8317e1cbcc073c66f443b8118d04dd238383e20bfd4",
            input={
                "prompt": prompt,
                "control_image": control_image_url,
                "control_type": "depth",  # 'depth' maps 3D volume. Use 'canny' for sketches.
                "control_strength": 0.85,  # How strictly it obeys the dummy image's pose
                "hf_lora": secure_lora_url,  # Inject Milo's identity
                "lora_scale": 0.95,  # High scale because the ControlNet is handling the pose
                "output_format": "png",
                "aspect_ratio": "16:9"
            }
        )

        # 3. Handle the output
        image_url = output[0] if isinstance(output, list) else output
        if not image_url:
            raise ValueError("No image URL returned from API.")

        print(f"✅ Generation Successful! URL: {image_url}")

        # (Your standard requests.get and R2 upload logic goes here...)

        return image_url

    except Exception as e:
        print(f"❌ Pipeline Failed: {e}")
        return None

async def generate_and_upload_keyframe(
        job_id: int,
        final_prompt: str,
        secure_lora_url: str,
        filename: str,
        r2_folder: str,
        conn: psycopg.AsyncConnection
):
    """
    Executes the FLUX image generation using Fal.ai, uploads to R2,
    and advances the database state machine.
    """
    print(f"\n🚀 [JOB {job_id}] Firing Fal.ai API for {filename}...")

    try:
        # 1. Lock the row to prevent duplicate processing by other workers
        # We use a subquery to fetch the ID from the static job_statuses table dynamically
        async with conn.cursor() as cursor:
            await cursor.execute("""
                        UPDATE claro3l.keyframes 
                        SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'processing') 
                        WHERE id = %s
                    """, (job_id,))
            await conn.commit()

        # 2. Execute Replicate

        image_url = generate_controlnet_keyframe()

        output_dir = Path("temp_story_frames")
        output_dir.mkdir(exist_ok=True)
        local_filepath = output_dir / f"{filename}.png"

        # 3. Intercept and decode Base64 strings OR fallback to standard network download
        if image_url.startswith("data:image"):
            # Extract the raw base64 string after the comma marker
            header, encoded_data = image_url.split(",", 1)
            image_bytes = base64.b64decode(encoded_data)

            with open(local_filepath, "wb") as f:
                f.write(image_bytes)
            print(f"💾 Decoded inline Base64 payload directly to disk.")
        else:
            response = await asyncio.to_thread(requests.get, image_url)
            response.raise_for_status()

            with open(local_filepath, "wb") as f:
                f.write(response.content)
            print(f"📥 Downloaded image via HTTP network request.")

            with open(local_filepath, "wb") as f:
                f.write(response.content)

        print(f"☁️ [JOB {job_id}] Pushing {filename} to R2...")

        # 4. Upload to Cloudflare R2
        await asyncio.to_thread(
            r2_uploader.upload_image,
            local_file_path=str(local_filepath),
            category=r2_folder
        )

        r2_domain = r2_uploader.get_r2_domain()
        final_r2_url = f"{r2_domain}/{r2_folder}/{filename}.png"

        # 5. Advance the State Machine to 'image_ready'
        async with conn.cursor() as cursor:
            await cursor.execute("""
                UPDATE claro3l.keyframes 
                SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'image_ready'), 
                    r2_image_url = %s 
                WHERE id = %s
            """, (final_r2_url, job_id))
            await conn.commit()

        if local_filepath.exists():
            os.remove(local_filepath)

        print(f"🎉 [JOB {job_id}] State Machine updated to 'image_ready'!")

    except Exception as e:
        print(f"❌ [JOB {job_id}] Failed: {e}")
        # Rollback the state to failed so it doesn't get stuck in 'processing' forever
        async with conn.cursor() as cursor:
            await cursor.execute("UPDATE claro3l.keyframes SET status = 'failed' WHERE id = %s", (job_id,))
            await conn.commit()


async def process_pending_image_queue(character: str, routine_category: str, db_uri: str, secure_lora_url: str):
    """
    Stateless worker that polls the database for ANY pending image jobs,
    assembles their dynamic prompts, and fires them concurrently.
    """
    print("\n🔍 Polling PostgreSQL for 'pending' image jobs...")

    async with await psycopg.AsyncConnection.connect(db_uri, row_factory=dict_row) as conn:
        async with conn.cursor() as cursor:
            # We join character_config to ensure we have the physical descriptions.
            # In a production schema, keyframes would likely have a character_id foreign key.
            # Here we assume we are generating for Milo based on previous context.
            await cursor.execute("""
                SELECT 
                    k.id, 
                    k.filename_slug, 
                    k.image_prompt, 
                    k.outfit_override, 
                    s.story_name,
                    s.routine_category,
                    c.character_name,
                    c.trigger_word, 
                    c.core_physical, 
                    c.default_outfit,
                    c.base_noun,
                    c.pronoun_subject,
                    c.pronoun_object,
                    c.pronoun_possessive,
                    cw.outfit_prompt AS resolved_wardrobe
                FROM claro3l.keyframes k
                JOIN claro3l.stories s ON k.story_id = s.id
                JOIN claro3l.job_statuses js ON k.status_id = js.id
                CROSS JOIN claro3l.character_config c
                LEFT JOIN claro3l.character_wardrobes cw 
                    ON cw.character_id = c.id 
                    AND cw.wardrobe_context = k.outfit_override
                WHERE LOWER(c.character_name) = %s 
                  AND LOWER(s.routine_category) = %s 
                  AND js.status_name = 'pending'
            """, (character.lower(), routine_category.lower()))
            pending_jobs = await cursor.fetchall()

            if not pending_jobs:
                print("📭 No pending image jobs found in queue.")
                return

            print(f"🚀 Found {len(pending_jobs)} pending jobs. Executing Fal.ai batch...")

            # Fal.ai handles concurrency much better than Replicate. We can safely fire
            # 3-5 concurrent requests without hitting instant 429 locks.
            semaphore = asyncio.Semaphore(3)

            async def throttled_job(job):
                async with semaphore:
                    # 1. Wardrobe Resolution Hierarchy:
                    # Use resolved table context -> fallback to hardcoded override -> fallback to default
                    if job["resolved_wardrobe"]:
                        active_outfit = job["resolved_wardrobe"]
                    elif job["outfit_override"]:
                        active_outfit = job["outfit_override"]
                    else:
                        active_outfit = job["default_outfit"]

                    # 2. Assemble the string safely with the new dynamic grammatical rules
                    final_prompt = job["image_prompt"].format(
                        trigger_word=job["trigger_word"],
                        character_description=f"{job['trigger_word']}, {job['core_physical']}",
                        active_outfit=active_outfit,
                        base_noun=job["base_noun"],
                        pronoun_subject=job["pronoun_subject"],
                        pronoun_object=job["pronoun_object"],
                        pronoun_possessive=job["pronoun_possessive"]
                    )

                    # We strip negative prompts here because FLUX models do not support them.

                    filename = f"{job['story_name'].lower().replace(" ", "_")}-{job['character_name'].lower()}_{job['filename_slug']}"
                    r2_folder = f"stories/{job['routine_category'].lower().replace(' ', '-')}/{job['story_name'].lower().replace(' ', '-')}/{job['character_name'].lower()}"

                    await generate_and_upload_fal_keyframe(
                        job_id=job['id'],
                        final_prompt=final_prompt,
                        secure_lora_url=secure_lora_url,
                        filename=filename,
                        r2_folder=r2_folder,
                        conn=conn
                    )

            tasks = [throttled_job(job) for job in pending_jobs[:1]]
            await asyncio.gather(*tasks)
            print("\n✅ Queue processing complete.")


if __name__ == "__main__":
    target_routine: str = "Dental Hygiene"
    target_character: str = "Milo"
    DB_URI = CommonDBUtils().get_db_uri()
    r2_lora_file_path = f"models/loras/{target_character.lower()}-edu-flux-fal-lora-v1.safetensors"

    # story_csv_path: Path = current_dir.parent.parent / "csv" / "milo_story_routine_prompts_v2.csv"
    # ingest_story_csv_to_postgres(str(story_csv_path), DB_URI)
    if not os.getenv("REPLICATE_API_TOKEN"):
        print("❌ Missing REPLICATE_API_TOKEN in your environment configurations.")
        sys.exit(1)

    r2_uploader = R2Uploader()
    print(f"🔐 Generating secure URL for LoRA: {r2_lora_file_path}...")
    secured_lora_url = r2_uploader.get_presigned_lora_url(r2_lora_file_path)
    control_image_url = generate_controlnet_keyframe()
    asyncio.run(generate_controlnet_keyframe(target_character, target_routine, DB_URI, secured_lora_url))
