# %%
import csv
import os
import re
import time
from pathlib import Path
from typing import Any, cast

import pandas as pd
import psycopg
import requests
from PIL import Image
from dotenv import load_dotenv
from psycopg.rows import dict_row
from pydantic import BaseModel, Field
from typing_extensions import List, Dict

# %%
# Safely resolve the base directory whether in a script or an interactive console
try:
    # This executes when running normally via terminal or PyCharm "Run" (e.g., python script.py)
    MODULE_BASE_DIR = Path(__file__).resolve().parent.parent
except NameError:
    # This fallback executes when running inside Jupyter Notebooks or PyCharm's Python Console
    MODULE_BASE_DIR = Path(os.getcwd()).resolve().parent.parent
    print(MODULE_BASE_DIR)
load_dotenv()
API_KEY = os.getenv("LEONARDO_API_KEY")
HEADERS = {
    "accept": "application/json",
    "content-type": "application/json",
    "authorization": f"Bearer {API_KEY}"
}
from db.common_db_utils import CommonDBUtils
# %%
class CharacterInfo(BaseModel):
    image_output_dir: Path
    init_image_id: str
    character_name: str
    target_CSV_name: str
    core_physical: str = ""
    default_outfit: str = ""
    trigger_word: str = ""
# %%
class PipelineState(BaseModel):
    pending_prompts: List[Dict[str, Any]]  # The list of prompts that need generation
    authorization_granted: bool            # Output of the pre-flight check
    completed_ids: List[str]               # Track successes for the final sync
    errors: List[str]
    character_info: CharacterInfo = Field(default_factory=CharacterInfo)
# %% [markdown]
# ### PART-1: Core logic in isolated nodes
# %%
def parse_csv_bool(value: Any) -> bool:
    """Safely converts CSV string payloads to python booleans."""
    return str(value).strip().lower() in ['true', '1', 'yes', 't', 'y']
# %%
def node_setup_and_ingest(state: PipelineState) -> PipelineState:
    """Reads CSV, securely upserts normalized schemas, and extracts pending prompts atomically."""
    char_info = state.character_info

    if not os.path.exists(char_info.image_output_dir):
        os.makedirs(char_info.image_output_dir)

    try:
        with psycopg.connect(DB_URI, row_factory=dict_row) as conn:
            with conn.cursor() as cursor:

                cursor.execute('''
                    INSERT INTO claro3l.character_config
                        (character_name, trigger_word, core_physical, default_outfit)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (character_name) DO UPDATE SET
                        trigger_word = EXCLUDED.trigger_word,
                        core_physical = EXCLUDED.core_physical,
                        default_outfit = EXCLUDED.default_outfit
                    RETURNING id
                ''', (char_info.character_name, char_info.trigger_word, char_info.core_physical, char_info.default_outfit))

                char_result = cast(Dict[str, Any], cursor.fetchone())
                assert char_result is not None, f"Failed to return ID for character: {char_info.character_name}"
                char_id = char_result['id']

                target_csv: Path = MODULE_BASE_DIR / "csv" / char_info.target_CSV_name

                if target_csv.exists():
                    with open(target_csv, mode='r', encoding='utf-8-sig') as file:
                        reader = csv.DictReader(file)

                        with conn.pipeline():
                            for row in reader:
                                # Process new columns
                                raw_cat_type = row.get('Category Type', 'routine').strip().lower()
                                category_type = raw_cat_type if raw_cat_type in ['baseline', 'routine'] else 'routine'

                                category_name = row.get('Category', '').strip()
                                action = row.get('Action Name', '').strip()
                                base_action_prompt = row.get('Base Prompt', '').strip()
                                image_exists = parse_csv_bool(row.get('Image Exists', 'False'))
                                generated_output_id = row.get('Generated Output ID', '')

                                img_exists_int = 1 if image_exists or generated_output_id else 0

                                # Inject the validated category_type dynamically
                                cursor.execute('''
                                    INSERT INTO claro3l.action_category (category_name, category_type)
                                    VALUES (%s, %s)
                                    ON CONFLICT (category_name) DO UPDATE SET category_type = EXCLUDED.category_type
                                    RETURNING id
                                ''', (category_name, category_type))

                                cat_result = cast(Dict[str, Any], cursor.fetchone())
                                assert cat_result is not None, f"Failed to return ID for category: {category_name}"
                                category_id = cat_result['id']

                                cursor.execute('''
                                    INSERT INTO claro3l.action_prompts
                                        (character_id, category_id, action_name, base_prompt, image_exists, generated_output_id)
                                    VALUES (%s, %s, %s, %s, %s, %s)
                                    ON CONFLICT (character_id, category_id, action_name, base_prompt) DO NOTHING
                                ''', (char_id, category_id, action, base_action_prompt, img_exists_int, generated_output_id))

                cursor.execute('''
                    SELECT p.id, c.category_name as category, p.action_name, p.base_prompt
                    FROM claro3l.action_prompts p
                    JOIN claro3l.action_category c ON p.category_id = c.id
                    WHERE p.image_exists = 0
                ''')

                state.pending_prompts = cursor.fetchall()
                state.authorization_granted = True

    except Exception as e:
        print(f"⚠️ Exception : {e}")
        state.authorization_granted = False
        state.errors.append(str(e))

    return state
# %%
def node_token_check(state: PipelineState) -> PipelineState:
    """Calculates cost based on state.pending_prompts and halts if unapproved."""
    if not state.pending_prompts:
        # Mutate the state by returning a dictionary with the exact key
        # LangGraph patches this into the active PipelineState automatically.
        return state

    char_info = state.character_info
    conn = None

    if not os.path.exists(char_info.image_output_dir):
        os.makedirs(char_info.image_output_dir)

    # DB URI injected via environment variables
    try:
        with psycopg.connect(DB_URI, row_factory=dict_row) as conn:
            with conn.cursor() as cursor:
                # Use an explicit JOIN against the schema, aliasing COUNT(*) for clean extraction
                cursor.execute('''
                    SELECT COUNT(*) AS pending_count 
                    FROM claro3l.action_prompts p
                    JOIN claro3l.character_config c ON p.character_id = c.id
                    WHERE p.image_exists = 0
                      AND c.character_name = %s
                ''', (char_info.character_name,))

                # Fetch exactly one row, extracting the specific integer value by its alias
                result = cast(Dict[str, Any], cursor.fetchone())
                pending_rows = result['pending_count']

    except Exception as e:
        print(f"⚠️ Exception : {e}")
    finally:
        if conn is not None:
            conn.close()

    if pending_rows == 0:
        print("\n✅ All database rows have generated output IDs. Nothing to run.")
        return state

    estimated_cost_per_image = 16
    total_estimated_cost = pending_rows * estimated_cost_per_image
    current_tokens = None
    try:
        res = requests.get("https://cloud.leonardo.ai/api/rest/v1/me", headers=HEADERS)
        if res.status_code == 200:
            data = res.json()
            user_details = data.get('user_details', [])

            if user_details and isinstance(user_details, list):
                details_dict = user_details[0]
                current_tokens = details_dict.get('subscriptionTokens')

                if current_tokens is not None:
                    print(f"💰 Remaining Balance: {current_tokens} tokens")
                else:
                    current_tokens = "UNKNOWN (Key Missing)"
                    print(f"💰 Remaining Balance: {current_tokens}")
            else:
                print("⚠️ API returned 200, but 'user_details' array was missing.")
        else:
            print(f"⚠️ API Error {res.status_code}: Could not fetch updated token balance.")
    except Exception as e:
        print(f"⚠️ Exception during balance check: {e}")

    print("\n" + "=" * 50)
    print("⚠️  PRE-FLIGHT GENERATION WARNING  ⚠️")
    print("=" * 50)
    print(f"Pending Images to Generate : {pending_rows}")
    print(f"Estimated Token Cost       : ~{total_estimated_cost} tokens")
    print(f"Current Account Balance    : {current_tokens} tokens")
    print("=" * 50)

    confirmation = input("Type 'Y' and press Enter to authorize this token spend: ")

    if confirmation.strip().upper() == 'Y':
        print("\n🚀 Authorization accepted. Engaging API loop...\n")
        state.authorization_granted = True
        return state
    else:
        print("\n🛑 Execution aborted by user. No tokens spent.")
        state.authorization_granted = False
        return state
# %%
def format_filename(character_name: str, category_name: str, action_name: str, prompt_id: int) -> str:
    """Generates a globally unique, OS-safe filename strictly bound to the database row."""

    # Strictly allow only alphanumeric characters and hyphens to prevent path traversal/OS errors
    def sanitize(text: str) -> str:
        # If your category still has the "Prefix:" format, split it first
        clean_text = text.split(':', 1)[-1] if ':' in text else text
        clean_text = clean_text.strip().lower()
        return re.sub(r'[^a-z0-9]+', '-', clean_text).strip('-')

    char_clean = sanitize(character_name)
    cat_clean = sanitize(category_name)
    act_clean = sanitize(action_name)

    # The trailing prompt_id is the anchor that guarantees 100% uniqueness
    return f"{char_clean}_{cat_clean}_{act_clean}_{prompt_id}.png"
# %%
def node_generate_images(state: PipelineState) -> PipelineState:
    """Loops through pending_prompts, replaces dynamic tokens from DB, and triggers generation."""
    char_info = state.character_info
    completed = []

    try:
        with psycopg.connect(DB_URI, row_factory=dict_row) as conn:
            with conn.cursor() as cursor:

                # Fetch style and character configuration variables
                cursor.execute('''
                    SELECT s.style_prefix, s.style_suffix, s.negative_prompt,
                           c.trigger_word, c.core_physical, c.default_outfit, c.init_image_id
                    FROM claro3l.app_styles s
                    CROSS JOIN claro3l.character_config c
                    WHERE s.style_name = 'Educational Vector'
                      AND c.character_name = %s
                ''', (char_info.character_name,))

                config = cast(Dict[str, Any], cursor.fetchone())

                if not config:
                    print("⚠️ Failed to load style or character configuration. Halting.")
                    state.authorization_granted = False
                    return state

                # Cache configurations for token insertion
                style_prefix = config['style_prefix']
                style_suffix = config['style_suffix']
                style_negative_prompt = config['negative_prompt']
                init_image_id = config['init_image_id']

                for prompt_data in state.pending_prompts:
                    filename = format_filename(
                        character_name=char_info.character_name,
                        category_name=prompt_data["category"],
                        action_name=prompt_data["action_name"],
                        prompt_id=prompt_data["id"]
                    )
                    output_filepath = char_info.image_output_dir / filename

                    if os.path.exists(output_filepath):
                        print(f"Skipping {filename}, already exists.")
                        continue

                    print(f"Generating: {filename}...")

                    # Extract cleanly formatted category description (handles "Prefix: Desc" structures)
                    raw_category = prompt_data.get("category", "")
                    category_desc = raw_category.split(':', 1)[-1].strip() if ':' in raw_category else raw_category

                    # Build a robust compilation context mapping layout tokens to database properties
                    prompt_context = {
                        "category_desc": category_desc,
                        "character_core": config["core_physical"],
                        "trigger_word": config["trigger_word"],
                        "default_outfit": config["default_outfit"]
                    }

                    # Fetch raw prompt layout containing templates like "{category_desc}. {character_core} standing..."
                    raw_base_prompt = prompt_data.get('base_prompt', '')

                    # Interpolate tokens securely using a safe format execution block
                    try:
                        interpolated_base = raw_base_prompt.format(**prompt_context)
                    except KeyError as e:
                        print(f"⚠️ Missing expected token wrapper in database config: {e}. Falling back to raw text.")
                        interpolated_base = raw_base_prompt

                    # Synthesize final positive generation string using the schema's global boundaries
                    final_positive_prompt = f"{style_prefix} {interpolated_base} {style_suffix}"
                    combined_prompt = f"Positive prompt:\n{final_positive_prompt}\n\nNEGATIVE PROMPT\n{style_negative_prompt}"

                    # API Payload Generation Block
                    url = "https://cloud.leonardo.ai/api/rest/v2/generations"
                    payload = {
                        "model": "gemini-2.5-flash-image",
                        "public": False,
                        "parameters": {
                            "height": 1024,
                            "width": 1024,
                            "prompt_enhance": "OFF",
                            "quantity": 1,
                            "prompt": combined_prompt,
                            "guidances": {
                                "image_reference": [
                                    {
                                        "image": {
                                            "id": init_image_id,
                                            "type": "UPLOADED"
                                        },
                                        "strength": "MID"
                                    }
                                ]
                            }
                        }
                    }

                    response = requests.post(url, json=payload, headers=HEADERS)
                    if response.status_code != 200:
                        print(f"Failed API Call: {response.text}")
                        continue

                    data = response.json()

                    # Dynamic V2 Parsing Block
                    if isinstance(data, list):
                        if len(data) > 0 and 'sdGenerationJob' in data[0]:
                            generation_id = data[0]['sdGenerationJob']['generationId']
                        else:
                            print(f"❌ Silent API Error (List format): {data}")
                            continue
                    elif isinstance(data, dict):
                        job_data = data.get('sdGenerationJob') or data.get('generate') or {}
                        generation_id = job_data.get('generationId')
                        if not generation_id:
                            print(f"❌ Fatal Extraction Error. Unrecognized schema: {data}")
                            continue
                    else:
                        print(f"❌ Unknown response type: {type(data)}")
                        continue

                    # Polling Loop
                    image_url: str = ''
                    while True:
                        time.sleep(5)
                        poll_res = requests.get(f"https://cloud.leonardo.ai/api/rest/v1/generations/{generation_id}",
                                                headers=HEADERS)
                        status_data = poll_res.json()
                        status = status_data['generations_by_pk']['status']

                        if status == 'COMPLETE':
                            image_data = status_data['generations_by_pk']['generated_images'][0]
                            image_url = image_data['url']
                            output_image_id = image_data['id']

                            cursor.execute('''
                                UPDATE claro3l.action_prompts
                                SET generated_output_id = %s, image_exists = 1
                                WHERE id = %s
                            ''', (output_image_id, prompt_data["id"]))

                            conn.commit()
                            break

                        elif status == 'FAILED':
                            print(f"⚠️ Generation failed on Leonardo servers for {char_info.character_name}")
                            break

                    # Download and File Output Processing
                    if image_url is not None:
                        print(f"Downloading active URL for {filename}...")
                        img_data = requests.get(image_url).content

                        with open(output_filepath, 'wb') as handler:
                            handler.write(img_data)

                        print(f"✅ Successfully saved {filename}")
                        completed.append(generation_id)
                    else:
                        print(f"⏭️ Skipping download for {filename} because no image URL was returned.")
                        state.authorization_granted = False
                        return state

                    try:
                        img = Image.open(output_filepath)
                        img.show()
                    except Exception as e:
                        state.authorization_granted = False
                        print(f"⚠️ Could not open image automatically: {e}")

                    print("-" * 50)
                    user_input = input("Press ENTER to generate the next action, or type 'Q' to quit: ")
                    if user_input.strip().upper() == 'Q':
                        state.authorization_granted = False
                        print("\n🛑 Automation loop terminated by user.")
                        break

                    print("\n🚀 Initiating next prompt...")
                    print("-" * 50)

                state.completed_ids = completed
                state.authorization_granted = True

    except Exception as e:
        state.authorization_granted = False
        print(f"⚠️ Exception occurred: {e}")
        return state

    return state
# %%
def node_final_sync(state: PipelineState) -> PipelineState:
    """Safely extracts character-specific statuses via composite keys and syncs to CSV."""
    char_info = state.character_info
    target_csv: Path = MODULE_BASE_DIR / "csv" / char_info.target_CSV_name

    if not target_csv.exists():
        print(f"❌ Error: Target CSV file not found at {target_csv}")
        state.authorization_granted = False
        return state

    df_csv = pd.read_csv(target_csv, encoding='utf-8-sig', keep_default_na=False)

    if 'Status' not in df_csv.columns:
        df_csv['Status'] = ''
    if 'Generated Output ID' not in df_csv.columns:
        df_csv['Generated Output ID'] = ''

    try:
        with psycopg.connect(DB_URI, row_factory=dict_row) as conn:
            with conn.cursor() as cursor:

                # Fetch category_name to build the composite key
                cursor.execute('''
                    SELECT c.category_name, p.action_name, p.generated_output_id
                    FROM claro3l.action_prompts p
                    JOIN claro3l.action_category c ON p.category_id = c.id
                    JOIN claro3l.character_config ch ON p.character_id = ch.id
                    WHERE ch.character_name = %s
                      AND p.generated_output_id != ''
                      AND p.generated_output_id IS NOT NULL
                ''', (char_info.character_name,))

                db_results = cursor.fetchall()

    except Exception as e:
        print(f"⚠️ Database exception during CSV sync: {e}")
        state.authorization_granted = False
        return state

    if not db_results:
        print("💡 No completed generations found in the database. CSV remains unchanged.")
        state.authorization_granted = True
        return state

    df_db = pd.DataFrame(db_results)

    # Construct the highly specific composite key in the DB DataFrame
    df_db['composite_key'] = df_db['category_name'] + "_" + df_db['action_name']
    id_map = df_db.set_index('composite_key')['generated_output_id'].to_dict()

    # Construct the exact same composite key in the CSV DataFrame
    df_csv['composite_key'] = df_csv['Category'] + "_" + df_csv['Action Name']

    # Map the IDs using the composite key, avoiding cross-category contamination
    df_csv['Generated Output ID'] = df_csv['composite_key'].map(id_map).fillna(df_csv['Generated Output ID'])

    target_mask = (df_csv['Generated Output ID'] != '') & (df_csv['Generated Output ID'].notna())
    df_csv.loc[target_mask, 'Status'] = 'Done'
    df_csv.loc[target_mask, 'Image Exists'] = True

    # Drop the temporary mapping column so it doesn't pollute the CSV file
    df_csv.drop(columns=['composite_key'], inplace=True)

    temp_file = target_csv.with_name(target_csv.name + '.tmp')
    df_csv.to_csv(temp_file, index=False, na_rep='', encoding='utf-8-sig')

    temp_file.replace(target_csv)

    affected_rows = df_csv[target_mask].shape[0]
    print(f"💾 Successfully synchronized {affected_rows} completed actions to {target_csv.name}")

    state.authorization_granted = True
    return state
# %%
def scrape_api_for_base_image(target_init_image_id):
    headers = {"accept": "application/json", "authorization": f"Bearer {API_KEY}"}

    # 1. Get User ID
    me_res = requests.get("https://cloud.leonardo.ai/api/rest/v1/me", headers=headers).json()
    user_id = me_res['user_details'][0]['user']['id']

    offset = 0
    limit = 50
    matched_image_ids = []

    print("Initiating brute-force API pagination...")

    while True:
        url = f"https://cloud.leonardo.ai/api/rest/v1/generations/user/{user_id}?offset={offset}&limit={limit}"
        response = requests.get(url, headers=headers)

        if response.status_code != 200:
            print(f"API Error: {response.status_code}")
            break

        data = response.json()
        generations = data.get('generations', [])

        if not generations:
            break # Reached the end of history

        for gen in generations:
            # Note: Leonardo's schema changes depending on V1 vs. V2 usage.
            # You must aggressively check keys to avoid KeyErrors.

            # Check V1 ControlNets
            controlnets = gen.get('controlnets', [])
            if controlnets:
                for cn in controlnets:
                    if cn.get('initImageId') == target_init_image_id:
                        images = gen.get('generated_images', [])
                        matched_image_ids.extend([img['id'] for img in images])

            # Check V2 Init Image / Image Prompts
            # This data is often buried in 'generation_elements' or completely absent
            # depending on how old the generation is.

        print(f"Scanned {offset + len(generations)} generations...")
        offset += limit
        time.sleep(1) # Respect rate limits

    return matched_image_ids
# %%
#derived_ivy_action_ids: list[str] = scrape_api_for_base_image("8c90397d-883f-4b66-9ae8-46c7292fb936")
#print(derived_ivy_action_ids)
# %% [markdown]
# ### DAG with Conditional Edges
# %%
from langgraph.graph import StateGraph, END

# 1. Initialize Graph
workflow: StateGraph = StateGraph(PipelineState)

# 2. Add Nodes
workflow.add_node("ingest", node_setup_and_ingest)
workflow.add_node("auth_check", node_token_check)
workflow.add_node("generate", node_generate_images)
workflow.add_node("sync_csv", node_final_sync)

# 3. Define the Router Function
def route_authorization(state: PipelineState) -> str:
    if state.authorization_granted:
        return "generate"
    return "end"

# 4. Define Edges
workflow.set_entry_point("ingest")
workflow.add_edge("ingest", "auth_check")

# The conditional edge decides whether to proceed or terminate based on the token check
workflow.add_conditional_edges(
    "auth_check",
    route_authorization,
    {
        "generate": "generate",
        "end": END
    }
)

workflow.add_edge("generate", "sync_csv")
workflow.add_edge("sync_csv", END)

# 5. Compile the Graph
app = workflow.compile()
app
# %%
# Build the nested Pydantic objects instead of a dictionary

db_utils = CommonDBUtils()
DB_URI = db_utils.get_db_uri()
initial_payload = PipelineState(
    character_info=CharacterInfo(
        character_name = "Ivy",
        init_image_id = str(os.getenv("IVY_BASE_IMAGE_ID")),
        image_output_dir = MODULE_BASE_DIR / 'images' / 'output' / 'ivy-images',
        target_CSV_name = "ivy_action_prompts_new.csv"
    ),
    authorization_granted = False,
    errors = [],
    pending_prompts = [],
    completed_ids = []
)
# %%
# Inject the payload and start the execution
# Pydantic intercepts 'initial_payload' and converts it into a PipelineState object.
print("🚀 Starting LangGraph Pipeline...")
app.invoke(initial_payload)
# %%
# Build the nested Pydantic objects instead of a dictionary
initial_payload = PipelineState(
    character_info=CharacterInfo(
        character_name = "Milo",
        init_image_id = str(os.getenv("MILO_BASE_IMAGE_ID")),
        image_output_dir = MODULE_BASE_DIR / 'images' / 'output' / 'milo-images',
        target_CSV_name = "milo_action_prompts_new.csv"
    ),
    authorization_granted = False,
    errors = [],
    pending_prompts = [],
    completed_ids = []
)
# %%
# Inject the payload and start the execution
# Pydantic intercepts 'initial_payload' and converts it into a PipelineState object.
print("🚀 Starting LangGraph Pipeline...")
app.invoke(initial_payload)
# %%
