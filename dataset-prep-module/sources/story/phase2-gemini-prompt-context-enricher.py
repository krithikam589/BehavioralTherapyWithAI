import os
import time
import json
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from google.ai.generativelanguage_v1 import GenerateContentResponse
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from story.gemini_prompt_audit_and_enricher import PromptAudit, PromptAuditor

load_dotenv()
try:
    # This executes when running normally via terminal or PyCharm "Run" (e.g., python script.py)
    MODULE_BASE_DIR = Path(__file__).resolve().parent.parent.parent
except NameError:
    # This fallback executes when running inside Jupyter Notebooks or PyCharm's Python Console
    MODULE_BASE_DIR = Path(os.getcwd()).resolve().parent.parent.parent
    #print(MODULE_BASE_DIR)
load_dotenv()


# Define the exact JSON structure we demand from Gemini
class EnrichedPrompts(BaseModel):
    enriched_flux_environment_rationale: str = Field(
        description="A 1-sentence explanation of what background makes the most logical sense for this action."
    )
    enriched_flux_generic_pose_prompt: str = Field(
        description="The structural blueprint prompt. Must use generic characters (e.g., 'a generic child'). Must include the hallucinated background. Must end with global style rules."
    )
    enriched_flux_keyframe_image_prompt: str = Field(
        description="The final prompt. Must use '{character_description} {active_outfit}'. Must explicitly include the EXACT SAME background described in the dummy prompt."
    )


def enrich_prompts_with_gemini(input_csv: Path, output_csv: Path):
    """
    Reads a sparse CSV into a Pandas DataFrame, asks Gemini to hallucinate and lock
    environmental context in-memory, and batch-saves a strictly formatted CSV ready for FLUX.
    """
    if not os.getenv("GEMINI_API_KEY"):
        raise ValueError("❌ Missing GEMINI_API_KEY in environment.")

    client = genai.Client()
    # Using the flash model for fast, cheap, high-volume text processing
    model_id = 'gemini-2.5-flash'

    system_instruction = """
    You are an expert Director of Photography for a 2D educational children's app.
    Your job is to read a sparse action description and INVENT the logical background environment.

    RULES FOR PROMPT GENERATION:
    1. If the action involves a puddle, hallucinate where it came from (e.g., an overflowing white pedestal sink, a knocked-over bucket).
    2. The 'enriched_flux_generic_pose_prompt' MUST use generic terms like "A generic child". 
    3. The 'enriched_flux_keyframe_image_prompt' MUST start with "{character_description} {active_outfit}".
    4. BOTH prompts MUST describe the exact same physical background to maintain ControlNet alignment.
    5. DO NOT INCLUDE GLOBAL ART STYLES. Do not write "Minimalist 2D flat vector" or "thick black outlines" or "white background". The downstream compiler handles this. Focus strictly on the physical action, the objects, and the environment.
    6. If there are multiple characters, describe the FOREGROUND character first, then the BACKGROUND character.
    7. STYLE BAKING (CRITICAL): FLUX does not support negative prompts. NEVER use negative phrasing (e.g., do not write "no 3D", "avoid gradients", or "without photorealism"). You must enforce the aesthetic strictly through the positive style definitions.
    """

    print(f"📄 Loading CSV into memory via Pandas: {input_csv}...")
    try:
        df = pd.read_csv(input_csv)
    except Exception as e:
        raise ValueError(f"❌ Failed to read CSV. Make sure {input_csv} exists. Error: {e}")

    # Add this conditional check before your loop or right after pd.read_csv()
    for col in [
        'Enriched FLUX Environment Rationale',
        'Enriched FLUX Generic Pose Prompt',
        'Enriched FLUX Keyframe Image Prompt'
    ]:
        if col not in df.columns:
            df[col] = ""

    print(f"🤖 Booting Gemini to enrich {len(df)} frames...\n")

    for index, row in df.iterrows():
        routine = row.get('Routine Category', 'Unknown')
        story = row.get('Story Name', 'Unknown')
        keyframe_prompt = row.get('Keyframe Image Prompt', '')
        generic_prompt = row.get('Generic Pose Prompt', '')

        # Skip empty rows or malformed NaNs from Pandas parsing
        if pd.isna(keyframe_prompt) or not str(keyframe_prompt).strip():
            continue
        if pd.isna(generic_prompt) or not str(generic_prompt).strip():
            continue
        if row.get('Audited'):
            continue

        print(f"🎬 Processing: [{routine}] {story} - Frame {row['Frame Order']}")

        user_prompt = f"Routine: {routine}\nStory: {story}\nKey Frame Image description: {keyframe_prompt}\nGeneric Pose Image Description: {generic_prompt} \nInvent the background and generate the prompts."

        max_retries = 3
        for attempt in range(max_retries):
            try:
                # Force Gemini to return a structured JSON object matching our Pydantic model
                response: GenerateContentResponse = client.models.generate_content(
                    model=model_id,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=EnrichedPrompts,
                        temperature=0.7  # Slight creativity for the background invention
                    )
                )

                # Parse the guaranteed JSON string
                result_data = json.loads(response.text)

                # Append the generated data to the specific row in RAM using Pandas .at locator
                df.at[index, 'Enriched FLUX Environment Rationale'] = result_data['enriched_flux_environment_rationale']
                df.at[index, 'Enriched FLUX Generic Pose Prompt'] = result_data['enriched_flux_generic_pose_prompt']
                df.at[index, 'Enriched FLUX Keyframe Image Prompt'] = result_data['enriched_flux_keyframe_image_prompt']

                print(f"   ↳ 🧠 Rationale: {result_data['enriched_flux_environment_rationale']}")
                break  # Success, break out of the retry loop

            except Exception as e:
                if attempt < max_retries - 1:
                    sleep_time = 2 ** attempt  # Exponential backoff: 1s, 2s...
                    print(f"   ⚠️ Network/API glitch ({type(e).__name__}). Retrying in {sleep_time}s...")
                    time.sleep(sleep_time)
                else:
                    print(f"   ❌ Gemini API Error after {max_retries} attempts: {e}")
                    df.at[index, 'Enriched FLUX Environment Rationale'] = "ERROR"
                    df.at[index, 'Enriched FLUX Generic Pose Prompt'] = "ERROR"
                    df.at[index, 'Enriched FLUX Keyframe Image Prompt'] = "ERROR"

    print(f"\n💾 Writing entire dataset to disk instantly...")
    # Dump the fully processed DataFrame back to disk in one atomic operation
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"🎉 Enrichment complete! Saved to {output_csv}")


if __name__ == "__main__":
    INPUT_FILE =  MODULE_BASE_DIR / "csv/claro_therapeutic_enriched_story_prompts.csv"
    OUTPUT_FILE = MODULE_BASE_DIR / "csv/claro_therapeutic_enriched_story_prompts_v2.csv"

    # You will need to `pip install pandas` if you haven't already.
    enrich_prompts_with_gemini(INPUT_FILE, OUTPUT_FILE)