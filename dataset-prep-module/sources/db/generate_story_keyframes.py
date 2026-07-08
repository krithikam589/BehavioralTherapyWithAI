import os
import sys
import asyncio
from typing import Any, Dict, cast, LiteralString

import requests
from pathlib import Path
from dotenv import load_dotenv

# Native v3 imports
import psycopg
from psycopg.rows import dict_row

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from storage.r2_uploader import R2Uploader
from db.common_db_utils import CommonDBUtils
import replicate

load_dotenv()

async def fetch_character_config(character_name: str, db_utils: CommonDBUtils) -> dict:
    """Asynchronously queries the 'character_config' table."""
    print(f"👤 Fetching profile for character: '{character_name}' from PostgreSQL...")

    # AsyncConnection + dict_row replaces psycopg2 RealDictCursor
    async with await psycopg.AsyncConnection.connect(db_utils.get_db_uri(), row_factory=dict_row) as conn:
        async with conn.cursor() as cursor:
            await cursor.execute(
                "SELECT * FROM character_config WHERE character_name = %s",
                (character_name,)
            )
            row = await cursor.fetchone()
            row = cast(Dict[str, Any], row)
            if not row:
                raise ValueError(f"Character '{character_name}' not found in database.")

            return row


async def fetch_story_prompts(routine_name: str, db_utils: CommonDBUtils) -> list[dict]:
    """Asynchronously fetches sequential story frames."""
    print(f"🗄️ Fetching sequence for routine: '{routine_name}' from PostgreSQL...")

    async with await psycopg.AsyncConnection.connect(db_utils.get_db_uri(), row_factory=dict_row) as conn:
        async with conn.cursor() as cursor:
            query: LiteralString = """
                SELECT sp.filename_slug, sp.prompt_text, sp.outfit_override
                FROM story_prompts sp
                JOIN stories s ON sp.story_id = s.id
                WHERE s.routine_name = %s
                ORDER BY sp.frame_order ASC
            """
            await cursor.execute(query, (routine_name,))
            rows = await cursor.fetchall()

            if not rows:
                raise ValueError(f"No prompts found for routine: '{routine_name}'")

            return rows


async def generate_and_upload_keyframe(
        final_prompt: str,
        negative_prompt: str,
        filename: str,
        version_hash: str,
        uploader: R2Uploader,
        r2_folder: str
):
    """Triggers Replicate using their native async client and pushes to R2."""
    print(f"🎨 [START] Generating {filename}...")

    try:
        # Replaced asyncio.to_thread with native async_run
        output = await replicate.async_run(
            version_hash,
            input={
                "prompt": final_prompt,
                "negative_prompt": negative_prompt,
                "num_inference_steps": 28,
                "guidance_scale": 3.5,
                "output_format": "png",
                "aspect_ratio": "16:9"
            }
        )

        image_url = output[0] if isinstance(output, list) else output

        if not image_url:
            print(f"❌ [FAILED] No image URL returned for {filename}")
            return

        print(f"📥 [DOWNLOAD] Fetching {filename}...")
        # requests is strictly synchronous, so keeping to_thread here is correct
        # unless you switch to aiohttp in the future.
        response = await asyncio.to_thread(requests.get, image_url)
        response.raise_for_status()

        output_dir = Path("temp_story_frames")
        output_dir.mkdir(exist_ok=True)
        local_filepath = output_dir / f"{filename}.png"

        with open(local_filepath, "wb") as f:
            f.write(response.content)

        print(f"☁️ [UPLOAD] Pushing {filename} to R2...")
        # Assuming your R2 uploader hasn't been rewritten with aiobotocore, to_thread is safe here.
        await asyncio.to_thread(
            uploader.upload_image,
            local_file_path=str(local_filepath),
            category=r2_folder
        )

        if local_filepath.exists():
            os.remove(local_filepath)

        print(f"✅ [SUCCESS] {filename} ready and cleaned up!")

    except Exception as e:
        print(f"❌ [ERROR] Failed to process {filename}: {e}")


async def generate_story_sequence(routine_name: str, character_name: str, db_utils: CommonDBUtils):
    """Orchestrates the asynchronous fetching and generation loop."""
    try:
        # Execute the database fetches sequentially or concurrently using await
        char_config, story_prompts = await asyncio.gather(
            fetch_character_config(character_name, db_utils),
            fetch_story_prompts(routine_name, db_utils)
        )
    except Exception as e:
        print(f"❌ Database Schema Error: {e}")
        return

    version_hash = "your-github-username/milo-educational-lora:latest-version-hash"
    uploader = R2Uploader()
    r2_folder = f"stories/{routine_name.lower().replace(' ', '-')}/{character_name.lower()}"

    print(f"\n🚀 Launching sequence for {character_name}'s {routine_name} routine...\n")

    tasks = []
    for frame in story_prompts:
        active_outfit = frame["outfit_override"]
        if not active_outfit:
            active_outfit = char_config["default_outfit"]

        final_prompt = frame["prompt_text"].format(
            trigger_word=char_config["trigger_word"],
            character_description=f"{char_config['trigger_word']}, {char_config['core_physical']}",
            active_outfit=active_outfit
        )

        char_filename = f"{character_name.lower()}_{frame['filename_slug']}"

        task = generate_and_upload_keyframe(
            final_prompt=final_prompt,
            negative_prompt=char_config["negative_prompt"] or "ugly, blurry, deformed",
            filename=char_filename,
            version_hash=version_hash,
            uploader=uploader,
            r2_folder=r2_folder
        )
        tasks.append(task)

    await asyncio.gather(*tasks)
    print(f"\n🎉 {character_name}'s '{routine_name}' sequence has completed and is securely stored in R2!")


if __name__ == "__main__":
    DB_URI = CommonDBUtils()
    if not os.getenv("REPLICATE_API_TOKEN"):
        print("❌ Missing REPLICATE_API_TOKEN in your environment configurations.")
        exit(1)

    TARGET_ROUTINE = "Dental Hygiene"
    TARGET_CHARACTER = "Milo"

    asyncio.run(generate_story_sequence(TARGET_ROUTINE, TARGET_CHARACTER, DB_URI))