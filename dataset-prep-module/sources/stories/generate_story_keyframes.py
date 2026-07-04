import os
import sqlite3
import asyncio
import replicate
import requests
from pathlib import Path
from dotenv import load_dotenv

import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from storage.r2_uploader import R2Uploader

load_dotenv()

DB_PATH = Path(current_dir).parent / "db" / "educational_app_persistence.db"


def fetch_character_config(character_name: str) -> dict:
    """Fetches the specific visual anchors for a character."""
    print(f"👤 Fetching profile for character: '{character_name}'...")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM character_config WHERE character_name = ?", (character_name,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise ValueError(f"Character '{character_name}' not found in database.")

    return dict(row)


def fetch_story_prompts(routine_name: str) -> dict:
    """Fetches the generic narrative frames for a routine."""
    print(f"🗄️ Fetching generic sequence for routine: '{routine_name}'...")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT sp.filename_slug, sp.prompt_text
        FROM story_prompts sp
        JOIN stories s ON sp.story_id = s.id
        WHERE s.routine_name = ?
        ORDER BY sp.frame_order ASC
    """, (routine_name,))

    rows = cursor.fetchall()
    conn.close()

    if not rows:
        raise ValueError(f"No prompts found for routine: '{routine_name}'")

    return {row["filename_slug"]: row["prompt_text"] for row in rows}


async def generate_and_upload_keyframe(
        final_prompt: str,
        negative_prompt: str,
        filename: str,
        version_hash: str,
        uploader: R2Uploader,
        r2_folder: str
):
    print(f"🎨 [START] Generating {filename}...")

    try:
        output = await asyncio.to_thread(
            replicate.run,
            version_hash,
            input={
                "prompt": final_prompt,
                "negative_prompt": negative_prompt,  # Now injecting the character's negative prompt!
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
        response = await asyncio.to_thread(requests.get, image_url)
        response.raise_for_status()

        output_dir = Path("temp_story_frames")
        output_dir.mkdir(exist_ok=True)
        local_filepath = output_dir / f"{filename}.png"

        with open(local_filepath, "wb") as f:
            f.write(response.content)

        print(f"☁️ [UPLOAD] Pushing {filename} to R2...")
        await asyncio.to_thread(
            uploader.upload_image,
            local_file_path=str(local_filepath),
            category=r2_folder
        )
        print(f"✅ [SUCCESS] {filename} ready!")

    except Exception as e:
        print(f"❌ [ERROR] Failed to process {filename}: {e}")


async def generate_story_sequence(routine_name: str, character_name: str):
    try:
        # 1. Fetch both data sources
        char_config = fetch_character_config(character_name)
        story_prompts = fetch_story_prompts(routine_name)
    except Exception as e:
        print(f"❌ Database Error: {e}")
        return

    # ⚠️ Replace with your actual Replicate LoRA model details!
    version_hash = "your-github-username/milo-educational-lora:latest-version-hash"
    uploader = R2Uploader()

    # Organize R2 storage by routine AND character
    r2_folder = f"stories/{routine_name.lower().replace(' ', '-')}/{character_name.lower()}"

    print(f"\n🚀 Launching sequence for {character_name}'s {routine_name} routine...\n")

    tasks = []
    for filename, generic_prompt in story_prompts.items():
        # 2. Inject the character's configuration into the generic prompt
        final_prompt = generic_prompt.format(
            trigger_word=char_config["trigger_word"],
            base_prompt=char_config["base_prompt"],
            base_suffix=char_config["base_suffix"]
        )

        # Give the file a character prefix (e.g., milo_01_bad_habit.png)
        char_filename = f"{character_name.lower()}_{filename}"

        task = generate_and_upload_keyframe(
            final_prompt=final_prompt,
            negative_prompt=char_config["negative_prompt"],
            filename=char_filename,
            version_hash=version_hash,
            uploader=uploader,
            r2_folder=r2_folder
        )
        tasks.append(task)

    await asyncio.gather(*tasks)
    print(f"\n🎉 {character_name}'s '{routine_name}' sequence is securely stored in R2!")


if __name__ == "__main__":
    if not os.getenv("REPLICATE_API_TOKEN"):
        print("❌ Missing REPLICATE_API_TOKEN in .env file.")
        exit(1)

    # Now you can easily generate the same routine for different characters!
    TARGET_ROUTINE = "Dental Hygiene"
    TARGET_CHARACTER = "Milo"

    asyncio.run(generate_story_sequence(TARGET_ROUTINE, TARGET_CHARACTER))