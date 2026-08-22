import asyncio
import os
import sys
from pathlib import Path
from typing import LiteralString, Any

import psycopg
import requests
from dotenv import load_dotenv
from psycopg.rows import dict_row

from client_api.fal_ai_flux_pipeline_client import FalPipelineClient
from client_api.leonardo_pipeline_client import LeonardoDualGuidanceClient
from db.common_db_utils import CommonDBUtils
from utility.unified_prompt_assembler import PromptAssembler

current_dir = Path(os.getcwd()).resolve()

from storage.r2_uploader import R2Uploader

r2_uploader = R2Uploader()

load_dotenv()

async def generate_and_upload_leonardo_keyframes(job_id: int,
        prompt: str,
        character_name: str,
        filename: str,
        r2_folder: str,
        prompt_stage: str,
        conn: psycopg.AsyncConnection
):
    """
    Iterates through PostgreSQL keyframes, triggers the Leonardo AI generation API,
    polls for completion, and archives the resulting images directly into Cloudflare R2.
    """
    generated_id: str = ""
    image_url: Any = None
    temp_filename: str = f"{filename}.png"
    try:
        # 1. Generate Image on Leonardo for A/B keyframe for the story based on the prompt stage
        with LeonardoDualGuidanceClient() as leonardo_client:
            if prompt_stage == "start":
                generated_id = leonardo_client.generate_image_a(prompt, character_name)
            elif prompt_stage == "end":
                generated_id = leonardo_client.generate_image_b_from_image_a(prompt, character_name, filename)
            else:
                print(f"   ❌ Incorrect prompt stage!")

            image_url = leonardo_client.poll_generation_completion(generation_id=generated_id,context_name=character_name)

        # 2. Download Image Locally
        print(f"   📥 Downloading image payload...")
        img_res = requests.get(image_url, stream=True)
        img_res.raise_for_status()

        with open(temp_filename, "wb") as f:
            for chunk in img_res.iter_content(chunk_size=8192):
                f.write(chunk)

        # 3. Push to Cloudflare R2 under structured path
        print(f"   ☁️ Uploading to R2 under '{r2_folder}/'...")
        r2_uploader.upload_image(temp_filename, r2_folder)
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
        # 4. Update Database State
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
                SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'pending') 
                WHERE id = %s
            """, (job_id,))
            await conn.commit()

################################################### Process Pending Keyframes from Story CSV #####################################

async def process_pending_image_queue(
        character: str,
        routine_category: str,
        db_uri: str,
        r2_lora_key: str,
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

            app_style_info = await cursor.fetchone()
            #app_style_info = cast(Dict[str, str], result)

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
                        if prompt_stage.__contains__("start") or prompt_stage.__eq__("both"):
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
                                prompt=final_keyframe_prompt,
                                character_name=character_info['character_name'],
                                filename=filename,
                                r2_folder=r2_folder,
                                prompt_stage="start",
                                conn=conn
                            )

                        if prompt_stage.__contains__("end") or prompt_stage.__eq__("both"):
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
                                prompt=final_keyframe_prompt,
                                character_name=character_info['character_name'],
                                filename=filename,
                                r2_folder=r2_folder,
                                prompt_stage="end",
                                conn=conn
                            )
                    else:
                        r2_folder = f"stories/{keyframe_info['routine_category'].lower().replace(' ', '-')}/{keyframe_info['story_name'].lower().replace(' ', '-')}/{character_info['character_name'].lower()}"
                        ## TODO: Modularity, seggregation for encapsulation and data hiding changes pending for Fal.ai API client code and calling 
                        async with FalPipelineClient() as fal_client_instance:
                            if prompt_stage.__contains__("start"):
                                filename = f"{keyframe_info['story_name'].lower().replace(" ", "_")}-{character_info['character_name'].lower()}_{keyframe_info['filename_slug']}_start"
                                final_keyframe_prompt = PromptAssembler.compile_keyframe_prompt("fal.ai",
                                                                                                job_in_hand['keyframe_info'],
                                                                                                job_in_hand['character_info'],
                                                                                                job_in_hand['grammer'],
                                                                                                "start",
                                                                                                app_style_info)
                                if with_controlnet:
                                    await fal_client_instance.generate_flux_controlnet_keyframe(
                                        job_id=keyframe_info['id'],
                                        generic_pose_prompt=final_generic_pose_prompt,
                                        final_prompt=final_keyframe_prompt,
                                        r2_lora_key=r2_lora_key,
                                        filename_slug=filename,
                                        r2_folder=r2_folder,
                                        conn=conn
                                    )
                                else:
                                    await fal_client_instance.generate_flux_lora_keyframe(
                                        job_id=keyframe_info['id'],
                                        prompt=final_keyframe_prompt,
                                        r2_lora_key=r2_lora_key,
                                        filename_slug=filename,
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
                                    await fal_client_instance.generate_and_upload_fal_flux_controlnet_keyframe(
                                        job_id=keyframe_info['id'],
                                        generic_pose_prompt=final_generic_pose_prompt,
                                        final_prompt=final_keyframe_prompt,
                                        r2_lora_key=r2_lora_key,
                                        filename=filename,
                                        r2_folder=r2_folder,
                                        conn=conn
                                    )
                                else:
                                    await fal_client_instance.generate_and_upload_fal_flux_keyframe(
                                        job_id=keyframe_info['id'],
                                        final_prompt=final_keyframe_prompt,
                                        r2_lora_key=r2_lora_key,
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

    asyncio.run(process_pending_image_queue(target_character,target_routine, DB_URI,"",False, "leonardo.ai", "both"))
    #asyncio.run(process_pending_image_queue(target_character, target_routine, DB_URI, r2_lora_file_path, True, "fal.ai"))