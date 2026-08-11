import os
import re
import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv
from google import genai
from google.genai import types

from db.common_db_utils import CommonDBUtils

load_dotenv()

DB_URI = CommonDBUtils().get_db_uri()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("❌ Missing GEMINI_API_KEY / GOOGLE_API_KEY in environment variables.")

ai_client = genai.Client(api_key=GEMINI_API_KEY)

SYSTEM_INSTRUCTION = """
You are a high-precision prompt synchronization engine for dual-guidance Image-to-Video (I2V) pipelines. 
Your sole objective is to take an initial frame prompt (Image A Prompt) and modify ONLY the character's active state based on the motion description (Video Motion Prompt) to create the terminal frame prompt (Image B Prompt).

CRITICAL SYNCHRONIZATION DIRECTIVES:
1. MAXIMAL STRING RETENTION: Retain the exact sentence structure, background layout descriptions, furniture descriptions, lighting keywords, and art style definitions from Image A Prompt word-for-word.
2. DELIBERATE POSE TRANSFORM: Locate the specific clauses describing the character's active pose, facial expression, and held objects. Rewrite ONLY those clauses to represent the terminal static state after the action in Video Motion Prompt completes.
3. PLACEHOLDER LOCK: You must keep all template placeholders ({character_description}, {active_outfit}, {pronoun_subject}, {pronoun_possessive}, {pronoun_object}, {base_noun}) exactly intact.
4. FRAMING & CROP INVARIANCE: Lock camera angle, field of view, and crop scale (e.g., close-up, waist-up, full-body) to match Image A identically.
5. OBJECT REVEALS & CONTAINERS: If Image B introduces a new held or manipulated item, verify that the item originates from an established container/surface in Image A or is actively retrieved in the motion prompt.
6. STRUCTURE MATCH: If Image A contains 'Positive Prompt:' and 'Negative Prompt:' sections, leave the 'Negative Prompt:' block completely identical and modify only action clauses in the 'Positive Prompt:' block.
7. NO WRAPPERS: Output the raw prompt text directly. Do not include markdown code blocks, preambles, or explanations.
"""


def verify_environmental_sync(prompt_a: str, prompt_b: str) -> bool:
    """
    [Certain] Strips dynamic action words to verify that static environmental anchors
    remain structurally aligned between both frames.
    """
    # Extract structural placeholders
    placeholders_a = set(re.findall(r"\{[a_zA-Z0-9_]+\}", prompt_a))
    placeholders_b = set(re.findall(r"\{[a_zA-Z0-9_]+\}", prompt_b))

    if placeholders_a != placeholders_b:
        print(f"   ⚠️ Sync Broken: Placeholders modified or dropped. Missing: {placeholders_a - placeholders_b}")
        return False

    # Extract background nouns to verify they weren't dropped or altered
    essential_anchors = ["sink", "mirror", "counter", "puddle", "floor", "wall", "table", "cup", "spoon", "fork",
                         "chart"]
    for anchor in essential_anchors:
        if (anchor in prompt_a.lower()) and (anchor not in prompt_b.lower()):
            print(f"   ⚠️ Sync Broken: Static asset '{anchor}' was missing in the generated Image B prompt.")
            return False

    return True


def sync_and_load_image_b():
    """
    Fetches missing Image B prompts, computes the synchronized end state via Gemini,
    validates environmental invariance, and updates the production data schema.
    """
    print("🗄️ Scanning database for unsynced animation frames...")

    with psycopg.connect(DB_URI, row_factory=dict_row) as conn:
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT 
                    k.id AS keyframe_id,
                    k.filename_slug,
                    k.audited_image_a_prompt,
                    v.motion_prompt
                FROM claro3l.keyframes k
                JOIN claro3l.videos v ON v.keyframe_id = k.id
                WHERE k.audited_image_b_prompt IS NULL 
                  OR k.audited_image_b_prompt = '';
            """)
            jobs = cursor.fetchall()

    if not jobs:
        print("📭 Zero alignment records found. Master sequence is fully synced.")
        return

    print(f"🔄 Synchronizing {len(jobs)} dual-guidance state transition(s)...\n")

    for idx, job in enumerate(jobs, start=1):
        kf_id = job["keyframe_id"]
        slug = job["filename_slug"]
        prompt_a = job["audited_image_a_prompt"]
        motion = job["motion_prompt"]

        print(f"[{idx}/{len(jobs)}] Processing Sync Target: '{slug}'")

        user_payload = (
            f"--- IMAGE A PROMPT (START STATE) ---\n{prompt_a}\n\n"
            f"--- VIDEO MOTION PROMPT (ACTION) ---\n{motion}\n\n"
            f"Generate perfectly synchronized IMAGE B PROMPT (END STATE):"
        )

        try:
            response = ai_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=user_payload,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.1,  # Driven lower to maximize word-for-word string match on background assets
                )
            )

            prompt_b = response.text.strip()

            # Safeguard against raw code blocks returned from unconstrained nodes
            if prompt_b.startswith("```"):
                prompt_b = re.sub(r"^```[a-zA-Z]*\n|```$", "", prompt_b).strip()

            # Validate structural integrity before pushing transactions
            if not verify_environmental_sync(prompt_a, prompt_b):
                raise ValueError("Generated terminal prompt failed background synchronization check.")

            with psycopg.connect(DB_URI) as update_conn:
                with update_conn.cursor() as update_cursor:
                    update_cursor.execute("""
                        UPDATE claro3l.keyframes
                        SET audited_image_b_prompt = %s
                        WHERE id = %s;
                    """, (prompt_b, kf_id))
                    update_conn.commit()

            print(f"   ✅ Atomic Sync Succeeded for Keyframe ID: {kf_id}")
            print(f"   📝 Synced Output B: {prompt_b[:140]}...\n")

        except Exception as e:
            print(f"   ❌ Execution blocked on keyframe ID {kf_id}: {e}\n")


if __name__ == "__main__":
    sync_and_load_image_b()