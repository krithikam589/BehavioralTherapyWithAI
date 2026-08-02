import csv
import os
from pathlib import Path
from typing import LiteralString, cast, Dict, Any

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from db.common_db_utils import CommonDBUtils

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

if __name__ == "__main__":

    DB_URI = CommonDBUtils().get_db_uri()

    story_csv_path: Path = current_dir.parent.parent / "csv" / "claro_therapeutic_enriched_story_prompts.csv"
    ingest_story_csv_to_postgres(str(story_csv_path), DB_URI)