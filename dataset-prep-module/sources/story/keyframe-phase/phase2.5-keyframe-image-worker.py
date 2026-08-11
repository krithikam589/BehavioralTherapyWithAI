import asyncio
import base64
import os
import sys
import time
from pathlib import Path
from typing import cast, Dict, LiteralString

import fal_client
import psycopg
import replicate
import requests
from dotenv import load_dotenv
from psycopg.rows import dict_row

from db.common_db_utils import CommonDBUtils
from utility.unified_prompt_assembler import PromptAssembler

current_dir = Path(os.getcwd()).resolve()

from storage.r2_uploader import R2Uploader

r2_uploader = R2Uploader()

load_dotenv()

################################################## Replicate Approach ###########################################################

async def generate_structural_dummy_replicate(
        action_description: str,
        filename: str
) -> str | None:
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

        output_dir = Path("../temp_poses")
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

async def generate_controlnet_keyframe_replicate(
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


################################################## Without ControlNet ###########################################################

async def generate_and_upload_fal_flux_keyframe(
        job_id: int,
        final_prompt: str,
        secure_lora_url: str,
        filename: str,
        r2_folder: str, # TODO: adding prompt_stage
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

        output_dir = Path("../temp_story_frames")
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
        r2_folder: str, # TODO: adding prompt_stage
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

        output_dir = Path("../temp_poses")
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

################################################### Google Leonardo Cloud API ####################################################

async def generate_and_upload_leonardo_keyframes(job_id: int,
        final_prompt: str,
        base_image_id: str,
        filename: str,
        r2_folder: str,
        prompt_stage: str,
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

        if prompt_stage == "start":
            query_string:LiteralString = """
                                    UPDATE claro3l.keyframes 
                                    SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'image_ready'), 
                                        r2_leonardo_keyframe_image_a_url  = %s 
                                    WHERE id = %s
                                """
        else:
            query_string: LiteralString = """
                                    UPDATE claro3l.keyframes 
                                    SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'image_ready'), 
                                        r2_leonardo_keyframe_image_b_url  = %s 
                                    WHERE id = %s
                                """
        # 6. Update Database State
        async with conn.cursor() as cursor:
            await cursor.execute(query_string, (final_r2_keyframe_url, job_id))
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

################################################### Process Pending Keyframes from Story CSV #####################################
async def process_pending_image_queue(
        character: str,
        routine_category: str,
        db_uri: str,
        secure_lora_url: str,
        with_controlnet: bool = True,
        api_source: str = "fal.ai",
        prompt_stage: str = "both"
):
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
                        'audited_image_a_prompt', k.audited_image_a_prompt,
                        'audited_image_b_prompt', k.audited_image_b_prompt,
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
                  AND k.audited = true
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
                    final_generic_pose_prompt = PromptAssembler.compile_generic_pose_prompt(job_in_hand['keyframe_info'], app_style_info)
                    # We strip negative prompts here because FLUX models do not support them.
                    keyframe_info = job_in_hand['keyframe_info']
                    character_info = job_in_hand['character_info']

                    if api_source == "leonardo.ai":
                        if prompt_stage.__contains__("start"):
                            filename = f"{keyframe_info['story_name'].lower().replace(" ", "_")}-{character_info['character_name'].lower()}_{keyframe_info['filename_slug']}_start"
                            final_keyframe_prompt = PromptAssembler.compile_keyframe_prompt("leonardo.ai",
                                                                                            job_in_hand['keyframe_info'],
                                                                                            job_in_hand['character_info'],
                                                                                            job_in_hand['grammer'],
                                                                                            "start",
                                                                                            app_style_info)
                            r2_folder = f"stories/leonardo/{keyframe_info['routine_category'].lower().replace(' ', '-')}/{keyframe_info['story_name'].lower().replace(' ', '-')}/{character_info['character_name'].lower()}"
                            await generate_and_upload_leonardo_keyframes(
                                job_id=keyframe_info['id'],
                                final_prompt=final_keyframe_prompt,
                                base_image_id=character_info['init_image_id'],
                                filename=filename,
                                r2_folder=r2_folder,
                                prompt_stage=prompt_stage,
                                conn=conn
                            )

                        if prompt_stage.__contains__("end"):
                            filename = f"{keyframe_info['story_name'].lower().replace(" ", "_")}-{character_info['character_name'].lower()}_{keyframe_info['filename_slug']}_end"
                            final_keyframe_prompt = PromptAssembler.compile_keyframe_prompt("leonardo.ai",
                                                                                            job_in_hand['keyframe_info'],
                                                                                            job_in_hand['character_info'],
                                                                                            job_in_hand['grammer'],
                                                                                            "end",
                                                                                            app_style_info)
                            r2_folder = f"stories/leonardo/{keyframe_info['routine_category'].lower().replace(' ', '-')}/{keyframe_info['story_name'].lower().replace(' ', '-')}/{character_info['character_name'].lower()}"
                            await generate_and_upload_leonardo_keyframes(
                                job_id=keyframe_info['id'],
                                final_prompt=final_keyframe_prompt,
                                base_image_id=character_info['init_image_id'],
                                filename=filename,
                                r2_folder=r2_folder,
                                prompt_stage=prompt_stage,
                                conn=conn
                            )
                    else:
                        r2_folder = f"stories/{keyframe_info['routine_category'].lower().replace(' ', '-')}/{keyframe_info['story_name'].lower().replace(' ', '-')}/{character_info['character_name'].lower()}"
                        if prompt_stage.__contains__("start"):
                            filename = f"{keyframe_info['story_name'].lower().replace(" ", "_")}-{character_info['character_name'].lower()}_{keyframe_info['filename_slug']}_start"
                            final_keyframe_prompt = PromptAssembler.compile_keyframe_prompt("fal.ai",
                                                                                            job_in_hand['keyframe_info'],
                                                                                            job_in_hand['character_info'],
                                                                                            job_in_hand['grammer'],
                                                                                            "start",
                                                                                            app_style_info)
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
                        if prompt_stage.__contains__("end"):
                            filename = f"{keyframe_info['story_name'].lower().replace(" ", "_")}-{character_info['character_name'].lower()}_{keyframe_info['filename_slug']}_end"
                            final_keyframe_prompt = PromptAssembler.compile_keyframe_prompt("fal.ai",
                                                                                            job_in_hand['keyframe_info'],
                                                                                            job_in_hand['character_info'],
                                                                                            job_in_hand['grammer'],
                                                                                            "end",
                                                                                            app_style_info)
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
            tasks = [throttled_job(job) for job in pending_jobs[:1]]
            await asyncio.gather(*tasks)
            print("\n✅ Queue processing complete.")

##################################################################################################################################
# Force Windows to use the standard Selector event loop required by psycopg3
# The older Windows select() system call is mathematically hard-capped at 512 concurrent sockets,
# meaning your application will instantly crash the moment your traffic scales beyond that limit.

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

if __name__ == "__main__":

    DB_URI = CommonDBUtils().get_db_uri()

    #story_csv_path: Path = current_dir.parent.parent / "csv" / "claro_therapeutic_enriched_story_prompts_v2.csv"

    target_routine: str = "Dental Hygiene"
    target_character: str = "Milo"
    #r2_lora_file_path = f"models/loras/{target_character.lower()}-edu-flux-fal-lora-v1.safetensors"

    #print(f"🔐 Generating secure URL for LoRA: {r2_lora_file_path}...")
    #secured_lora_url = r2_uploader.get_presigned_lora_url(r2_lora_file_path)

    asyncio.run(process_pending_image_queue(target_character,target_routine, DB_URI,"",False, "leonardo.ai", "end"))
    #asyncio.run(process_pending_image_queue(target_character, target_routine, DB_URI, secured_lora_url, True, "fal.ai"))