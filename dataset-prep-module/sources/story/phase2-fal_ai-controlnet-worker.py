import base64
import csv
import os
import sys
import asyncio
import time
from typing import LiteralString, cast, Dict, Any

import requests
import psycopg
from psycopg.rows import dict_row
from pathlib import Path
from dotenv import load_dotenv
import fal_client

from db.common_db_utils import CommonDBUtils
from utility.unified_prompt_assembler import PromptAssembler

current_dir = Path(os.getcwd()).resolve()

from storage.r2_uploader import R2Uploader

r2_uploader = R2Uploader()

load_dotenv()

################################################## CSV UPLOAD ###########################################################

def ingest_story_csv_to_postgres(csv_filepath: str, db_url: str):
    """
    Parses the normalized CSV and safely upserts the hierarchical data into PostgreSQL.
    Maps Routine Category -> Story Name -> Frames -> Video Prompts.
    """
    print(f"📄 Parsing CSV: {csv_filepath}...")

    routines_map = {}

    if not os.path.exists(csv_filepath):
        print(f"❌ File not found: {csv_filepath}")
        return

    if not db_url:
        print("❌ Missing DATABASE_URL in environment.")
        return

    try:
        # 1. Parse CSV into a Composite-Keyed Dictionary
        with open(csv_filepath, mode='r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                r_category = row['Routine Category'].strip()
                s_name = row['Story Name'].strip()
                s_desc = row['Story Description'].strip()

                # The composite key prevents distinct stories in the same category from merging
                story_key = (r_category, s_name)

                if story_key not in routines_map:
                    routines_map[story_key] = {
                        "routine_category": r_category,
                        "story_name": s_name,
                        "description": s_desc,
                        "frames": []
                    }

                # Defensively capture the description if it appears on a later row
                if s_desc and not routines_map[story_key]["description"]:
                    routines_map[story_key]["description"] = s_desc

                routines_map[story_key]["frames"].append(row)

        print(f"✅ Found {len(routines_map)} distinct stories. Connecting to PostgreSQL...")

        # Establish connection using psycopg v3 (automatically closes on exit)
        with psycopg.connect(db_url, row_factory=dict_row) as conn:
            # Explicit transaction management in psycopg 3
            with conn.transaction():
                with conn.cursor() as cursor:
                    for routine_category, data in routines_map.items():
                        print(f"🔄 Processing Routine: {routine_category}")

                        # 1. UPSERT the Parent Story
                        # or update the description if it already exists, securely returning the ID.
                        upsert_story_sql: LiteralString= """
                            INSERT INTO claro3l.stories (routine_category, story_name, description)
                            VALUES (%s, %s, %s)
                            ON CONFLICT (routine_category, story_name)
                            DO UPDATE SET
                                description = EXCLUDED.description
                            RETURNING id;
                        """
                        cursor.execute(upsert_story_sql, (
                            data["routine_category"],
                            data["story_name"],
                            data["description"] if data["description"] else None
                        ))

                        story_id = cast(Dict[str, Any], cursor.fetchone())['id']

                        # 2. Flush Old Frames
                        # To prevent duplicate keyframes from stacking up on subsequent CSV uploads,
                        # we wipe the existing frames for this specific story_id.
                        # The CASCADE constraint doesn't cover CSV re-uploads, only parent deletion.
                        cursor.execute("DELETE FROM claro3l.keyframes WHERE story_id = %s;", (story_id,))

                        # 3. Batch Insert New Frames
                        insert_prompt_sql : LiteralString = """
                            INSERT INTO claro3l.keyframes (story_id, frame_order, filename_slug, flux_generic_pose_prompt, flux_keyframe_image_prompt,
                                                           enriched_flux_environment_rationale, enriched_flux_generic_pose_prompt,
                                                           enriched_flux_keyframe_image_prompt,audited_prompt, outfit_override, audited)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            RETURNING id;
                        """
                        insert_video_sql: LiteralString = """
                            INSERT INTO claro3l.videos 
                            (keyframe_id, motion_prompt)
                            VALUES (%s, %s);
                        """

                        for frame in data["frames"]:
                            # Convert empty strings to actual Postgres NULLs for the override
                            outfit = frame['Outfit Override'].strip()
                            outfit_val = outfit if outfit else None
                            cursor.execute(
                                insert_prompt_sql,
                                (
                                    story_id,
                                    int(frame['Frame Order']),
                                    frame['Filename Slug'].strip(),
                                    frame['Generic Pose Prompt'].strip(),
                                    frame['Keyframe Image Prompt'].strip(),
                                    frame['Enriched FLUX Environment Rationale'].strip(),
                                    frame['Enriched FLUX Generic Pose Prompt'].strip(),
                                    frame['Enriched FLUX Keyframe Image Prompt'].strip(),
                                    frame['Audited Prompt'].strip(),
                                    outfit_val
                                )
                            )
                            # Extract the newly generated ID from the prompt table to link the video
                            keyframe_id = cast(Dict[str, Any], cursor.fetchone())['id']

                            # Only insert into story_videos if a video prompt actually exists in the CSV
                            video_prompt = frame.get('Video Motion Prompt', '').strip()
                            if video_prompt:
                                cursor.execute(insert_video_sql, (keyframe_id, video_prompt))

                        print(f"  ✅ Inserted {len(data['frames'])} frames mapped to Story ID: {story_id}")
                        # Safely extract the description, falling back to an empty string if None
                        desc = data.get('description')

                        # Build a clean suffix only if the description exists
                        desc_text = f" - {desc}" if desc else ""

                        # Use single quotes for dictionary keys inside a double-quoted f-string
                        print(f"🎉 Inserted video prompt for `{data['story_name']}`{desc_text} to Story ID: {story_id}\n")
        print("\n🎉 CSV Ingestion Complete! Data is safely committed.")

    except psycopg.Error as ex:
        # Psycopg 3 context managers automatically roll back and close connections on failure
        print(f"\n❌ PostgreSQL Transaction Failed & Rolled Back: {ex}")

################################################## Without ControlNet ###########################################################

async def generate_and_upload_fal_flux_keyframe(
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

        # 2. Execute Fal.ai Inference
        # We use fal-ai/flux-lora which allows dynamic LoRA injection at inference time
        output = await asyncio.to_thread(
            fal_client.subscribe,
            "fal-ai/flux-lora",
            arguments={
                "prompt": final_prompt,
                "loras": [{
                    "path": secure_lora_url,
                    "scale": 1.0
                }],
                "image_size": "landscape_16_9",
                "num_inference_steps": 28,
                "guidance_scale": 3.5,
                "sync_mode": True
            }
        )

        # Fal returns a strict JSON object, not a mixed list/string like Replicate
        images = output.get("images", [])
        if not images or "url" not in images[0]:
            raise ValueError(f"Invalid response from Fal.ai: {output}")

        image_url = images[0]["url"]
        print(f"✅ [JOB {job_id}] Generation Successful! Fetching from Fal...")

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
                    r2_fal_flux_keyframe_image_url = %s 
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

################################################### CONTROLNET APPROACH ##########################################################

async def generate_and_upload_fal_flux_controlnet_keyframe(
        job_id: int,
        generic_pose_prompt: str,
        final_prompt: str,
        lora_url: str,
        filename: str,
        r2_folder: str,
        conn
):
    """
    Two-Step Pipeline: Generates a structural dummy via Schnell,
    then passes that URL to the ControlNet+LoRA endpoint.
    """
    temp_path = f"{filename}.png"

    try:
        # 1. Generate Structural Dummy Pose
        print(f"🦴 [JOB {job_id}] Generating structural dummy pose via FLUX Schnell...")
        generic_pose_response = await asyncio.to_thread(
            fal_client.run,
            "fal-ai/flux/schnell",
            arguments={
                "prompt": generic_pose_prompt,
                "image_size": "landscape_16_9",
                "num_inference_steps": 4
                # CRITICAL: sync_mode=True is omitted. We NEED a hosted URL,
                # not a giant base64 string, to pass into the next API call.
            }
        )

        generic_pose_images = generic_pose_response.get("images", [])
        if not generic_pose_images or "url" not in generic_pose_images[0]:
            raise ValueError(f"Failed to get dummy URL: {generic_pose_response}")

        generic_pose_url = generic_pose_images[0]["url"]
        print(f"🔗 [JOB {job_id}] Generic pose secured: {generic_pose_url[:50]}...")

        output_dir = Path("temp_poses")
        output_dir.mkdir(exist_ok=True)
        local_filepath = output_dir / f"{filename}.png"

        if generic_pose_url.startswith("data:image"):
            header, encoded_data = generic_pose_url.split(",", 1)
            with open(local_filepath, "wb") as f:
                f.write(base64.b64decode(encoded_data))
        else:
            # You MUST await the thread, otherwise generic_pose_response is a coroutine
            generic_pose_response = await asyncio.to_thread(requests.get, generic_pose_url)
            generic_pose_response.raise_for_status()
            with open(local_filepath, "wb") as f:
                f.write(generic_pose_response.content)

        print(f"☁️ Uploading generic pose image to R2 'poses/' directory...")
        r2_folder_pose = "poses"

        # Upload using your existing architecture
        await asyncio.to_thread(
            r2_uploader.upload_image,
            local_file_path=str(local_filepath),
            category=r2_folder_pose
        )

        # Clean up local file
        if local_filepath.exists():
            os.remove(local_filepath)

        r2_domain = r2_uploader.get_r2_domain()
        final_r2_pose_url = f"{r2_domain}/{r2_folder_pose}/{filename}.png"
        print(f"✅ Structural dummy ready at: {final_r2_pose_url}")

        # 2. Fire ControlNet + LoRA Generation
        print(f"🎨 [JOB {job_id}] Firing ControlNet + LoRA render...")
        final_output = await asyncio.to_thread(
            fal_client.run,
            "fal-ai/flux-general",
            arguments={
                "prompt": final_prompt,
                "control_image_url": final_r2_pose_url,
                "control_type": "depth",
                "loras": [{"path": lora_url, "scale": 0.95}],
                "image_size": {
                    "width": 1280,
                    "height": 720
                },
                "sync_mode": True  # Safe to use inline Base64 here for fast disk write
            }
        )

        images = final_output.get("images", [])
        if not images or "url" not in images[0]:
            raise ValueError(f"Invalid response from Fal.ai ControlNet: {final_output}")

        image_url = images[0]["url"]

        # 3. Intercept and decode Base64 strings OR fallback to network download
        if image_url.startswith("data:image"):
            header, encoded_data = image_url.split(",", 1)
            with open(temp_path, "wb") as f:
                f.write(base64.b64decode(encoded_data))
            print(f"💾 [JOB {job_id}] Decoded inline Base64 payload directly to disk.")
        else:
            response = await asyncio.to_thread(requests.get, image_url)
            response.raise_for_status()
            with open(temp_path, "wb") as f:
                f.write(response.content)

        # 4. Upload to Cloudflare R2
        print(f"☁️ [JOB {job_id}] Pushing {filename} to R2...")
        await asyncio.to_thread(r2_uploader.upload_image, temp_path, r2_folder)
        r2_domain = r2_uploader.get_r2_domain()
        final_r2_keyframe_url = f"{r2_domain}/{r2_folder}/{temp_path}"

        # 5. Update Database State
        async with conn.cursor() as cursor:
            await cursor.execute("""
                UPDATE claro3l.keyframes 
                SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'image_ready'), 
                    r2_fal_flux_generic_image_url = %s,
                    r2_fal_flux_keyframe_image_url = %s 
                WHERE id = %s
            """, (final_r2_pose_url,final_r2_keyframe_url, job_id))
            await conn.commit()

        os.remove(temp_path)
        print(f"✅ [JOB {job_id}] State updated to 'image_ready'.")

    except Exception as e:
        print(f"❌ [JOB {job_id}] Failed: {e}")
        if os.path.exists(temp_path):
            os.remove(temp_path)
        async with conn.cursor() as cursor:
            await cursor.execute("""
                UPDATE claro3l.keyframes 
                SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'failed') 
                WHERE id = %s
            """, (job_id,))
            await conn.commit()

async def generate_and_upload_leonardo_keyframes(job_id: int,
        final_prompt: str,
        base_image_id: str,
        filename: str,
        r2_folder: str,
        conn: psycopg.AsyncConnection
):
    """
    Iterates through PostgreSQL keyframes, triggers the Leonardo AI generation API,
    polls for completion, and archives the resulting images directly into Cloudflare R2.
    """
    uploader = R2Uploader()
    temp_filename = f"{filename}.png"
    leonardo_api_key = os.getenv("LEONARDO_API_KEY")
    leonardo_style_id = os.getenv("LEONARDO_DEFAULT_STYLE_ID")

    headers = {
        "accept": "application/json",
        "content-type": "application/json",
        "authorization": f"Bearer {leonardo_api_key}"
    }

    # API Payload Generation Block
    base_url = "https://cloud.leonardo.ai/api/rest"
    payload = {
        "model": "gemini-2.5-flash-image",
        "public": False,
        "parameters": {
            "height": 1024,
            "width": 1024,
            "prompt_enhance": "OFF",
            "quantity": 1,
            "prompt": final_prompt,
            "style_ids": [leonardo_style_id],
            "guidances": {
                "image_reference": [
                    {
                        "image": {
                            "id": base_image_id,
                            "type": "UPLOADED"
                        },
                        "strength": "MID"
                    }
                ]
            }
        }
    }

    try:
        response = requests.post(f"{base_url}/v2/generations", json=payload, headers=headers)
        response.raise_for_status()
        res_data = response.json()

        # Extract generation ID from Leonardo response structure
        generation_id = res_data.get("generate", {}).get("generationId")
        if not generation_id:
            print(f"   ❌ Failed to retrieve generationId for {filename}. Response: {res_data}")
            return

        print(f"   ⏳ Generation queued (ID: {generation_id}). Polling for asset...")

        # 3. Polling Loop for Completion
        image_url = None
        max_polls = 30
        poll_interval = 10  # seconds

        for attempt in range(max_polls):
            time.sleep(poll_interval)
            poll_res = requests.get(f"{base_url}/v1/generations/{generation_id}", headers=headers)
            poll_res.raise_for_status()
            poll_data = poll_res.json()

            generations = poll_data.get("generations_by_pk", {})
            status = generations.get("status")

            if status == "COMPLETE":
                images = generations.get("generated_images", [])
                if images:
                    image_url: str = images[0].get("url")
                break
            elif status == "FAILED":
                print(f"   ❌ Leonardo generation failed on server for {filename}.")
                break
            else:
                print(f"   [PROCESSING] Status: {status}... (Attempt {attempt + 1}/{max_polls})")

        if not image_url:
            print(f"   ❌ Timed out or failed to fetch image URL for {filename}.")
            return

        # 4. Download Image Locally
        print(f"   📥 Downloading image payload...")
        img_res = requests.get(image_url, stream=True)
        img_res.raise_for_status()

        with open(temp_filename, "wb") as f:
            for chunk in img_res.iter_content(chunk_size=8192):
                f.write(chunk)

        # 5. Push to Cloudflare R2 under structured path
        print(f"   ☁️ Uploading to R2 under '{r2_folder}/'...")
        uploader.upload_image(temp_filename, r2_folder)
        r2_domain = r2_uploader.get_r2_domain()
        final_r2_keyframe_url = f"{r2_domain}/{r2_folder}/{temp_filename}"

        # 6. Update Database State
        async with conn.cursor() as cursor:
            await cursor.execute("""
                        UPDATE claro3l.keyframes 
                        SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'image_ready'), 
                            r2_leonardo_keyframe_image_url = %s 
                        WHERE id = %s
                    """, (final_r2_keyframe_url, job_id))
            await conn.commit()
        # Clean up local temporary file
        if os.path.exists(temp_filename):
            os.remove(temp_filename)

        print(f"   ✅ Success! {filename}.png archived to R2.")
        print(f"✅ [JOB {job_id}] State updated to 'image_ready'.")

    except Exception as e:
        print(f"❌ [JOB {job_id}] Failed: {e}")
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
        async with conn.cursor() as cursor:
            await cursor.execute("""
                UPDATE claro3l.keyframes 
                SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'failed') 
                WHERE id = %s
            """, (job_id,))
            await conn.commit()

async def process_pending_image_queue(character: str, routine_category: str, db_uri: str, secure_lora_url: str,  with_controlnet: bool = True, api_source: str = "fal.ai"):
    """
    Stateless worker that polls the database for ANY pending image jobs,
    assembles their dynamic prompts, and fires them concurrently.
    api_source = "fal.ai" or "leonardo.ai"
    """
    print("\n🔍 Polling PostgreSQL for 'pending' image jobs...")

    async with await psycopg.AsyncConnection.connect(db_uri, row_factory=dict_row) as conn:
        async with conn.cursor() as cursor:
            # We join character_config to ensure we have the physical descriptions.
            # In a production schema, keyframes would likely have a character_id foreign key.
            # Here we assume we are generating for Milo based on previous context.
            await cursor.execute("""
                SELECT 
                    json_build_object(
                        'id', k.id, 
                        'filename_slug', k.filename_slug,
                        'enriched_flux_environment_rationale', k.enriched_flux_environment_rationale,
                        'enriched_flux_generic_pose_prompt', k.enriched_flux_generic_pose_prompt,
                        'enriched_flux_keyframe_image_prompt', k.enriched_flux_keyframe_image_prompt, 
                        'outfit_override', k.outfit_override, 
                        'story_name', s.story_name,
                        'routine_category', s.routine_category) AS keyframe_info,
                    json_build_object(
                        'character_name', c.character_name,
                        'init_image_id', c.init_image_id,
                        'trigger_word', c.trigger_word, 
                        'core_physical', c.core_physical, 
                        'default_outfit', c.default_outfit,
                        'resolved_wardrobe', cw.outfit_prompt) AS character_info,
                    json_build_object(
                        'base_noun', c.base_noun,
                        'pronoun_subject', c.pronoun_subject,
                        'pronoun_object', c.pronoun_object,
                        'pronoun_possessive', c.pronoun_possessive) AS grammer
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

            print(f"🚀 Found {len(pending_jobs)} pending jobs. Executing {api_source} batch...")

            # Fetch App style
            await cursor.execute("""
                SELECT s.style_prefix, s.style_suffix, s.negative_prompt
                FROM claro3l.app_styles s
                WHERE s.style_name = 'Educational Vector FLUX'
            """)

            result = await cursor.fetchone()
            app_style_info = cast(Dict[str, str], result)

            if not app_style_info:
                print("⚠️ Failed to load style Halting.")

            # Fal.ai handles concurrency much better than Replicate. We can safely fire
            # 3-5 concurrent requests without hitting instant 429 locks.
            semaphore = asyncio.Semaphore(2)

            async def throttled_job(job_in_hand):
                async with semaphore:
                    final_keyframe_prompt = PromptAssembler.compile_keyframe_prompt(job_in_hand['keyframe_info'], job_in_hand['character_info'], job_in_hand['grammer'], app_style_info)
                    final_generic_pose_prompt = PromptAssembler.compile_generic_pose_prompt(job_in_hand['keyframe_info'], app_style_info)
                    # We strip negative prompts here because FLUX models do not support them.
                    keyframe_info = job_in_hand['keyframe_info']
                    character_info = job_in_hand['character_info']
                    filename = f"{keyframe_info['story_name'].lower().replace(" ", "_")}-{character_info['character_name'].lower()}_{keyframe_info['filename_slug']}"

                    if api_source == "leonardo.ai":
                        r2_folder = f"stories/leonardo/{keyframe_info['routine_category'].lower().replace(' ', '-')}/{keyframe_info['story_name'].lower().replace(' ', '-')}/{character_info['character_name'].lower()}"
                        await generate_and_upload_leonardo_keyframes(
                            job_id=keyframe_info['id'],
                            final_prompt=final_keyframe_prompt,
                            base_image_id=character_info['init_image_id'],
                            filename=filename,
                            r2_folder=r2_folder,
                            conn=conn
                        )
                    else:
                        r2_folder = f"stories/{keyframe_info['routine_category'].lower().replace(' ', '-')}/{keyframe_info['story_name'].lower().replace(' ', '-')}/{character_info['character_name'].lower()}"
                        if with_controlnet:
                            await generate_and_upload_fal_flux_controlnet_keyframe(
                                job_id=keyframe_info['id'],
                                generic_pose_prompt=final_generic_pose_prompt,
                                final_prompt=final_keyframe_prompt,
                                lora_url=secure_lora_url,
                                filename=filename,
                                r2_folder=r2_folder,
                                conn=conn
                            )
                        else:
                            await generate_and_upload_fal_flux_keyframe(
                                job_id=keyframe_info['id'],
                                final_prompt=final_keyframe_prompt,
                                secure_lora_url=secure_lora_url,
                                filename=filename,
                                r2_folder=r2_folder,
                                conn=conn
                            )

            tasks = [throttled_job(job) for job in pending_jobs]
            await asyncio.gather(*tasks)
            print("\n✅ Queue processing complete.")

##########################################################################################################################################
# Force Windows to use the standard Selector event loop required by psycopg3
# The older Windows select() system call is mathematically hard-capped at 512 concurrent sockets,
# meaning your application will instantly crash the moment your traffic scales beyond that limit.

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

if __name__ == "__main__":

    DB_URI = CommonDBUtils().get_db_uri()

    story_csv_path: Path = current_dir.parent.parent / "csv" / "claro_therapeutic_enriched_story_prompts.csv"
    ingest_story_csv_to_postgres(str(story_csv_path), DB_URI)

    target_routine: str = "Morning"
    #target_character: str = "Milo"
    #r2_lora_file_path = f"models/loras/{target_character.lower()}-edu-flux-fal-lora-v1.safetensors"

    #print(f"🔐 Generating secure URL for LoRA: {r2_lora_file_path}...")
    #secured_lora_url = r2_uploader.get_presigned_lora_url(r2_lora_file_path)

    #asyncio.run(process_pending_image_queue(target_character,target_routine, DB_URI, secured_lora_url,False, "leonardo.ai"))
