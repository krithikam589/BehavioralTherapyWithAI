# %%
from typing_extensions import List, Dict, Any

import sqlite3
import csv
import os
import time
import requests
import re
from dotenv import load_dotenv
from PIL import Image
from pathlib import Path
import pandas as pd
from pydantic import BaseModel, Field
# %%
# Safely resolve the base directory whether in a script or an interactive console
try:
    # This executes when running normally via terminal or PyCharm "Run" (e.g., python script.py)
    MODULE_BASE_DIR = Path(__file__).resolve().parent
except NameError:
    # This fallback executes when running inside Jupyter Notebooks or PyCharm's Python Console
    MODULE_BASE_DIR = Path(os.getcwd()).resolve().parent
    print(MODULE_BASE_DIR)
load_dotenv()
API_KEY = os.getenv("LEONARDO_API_KEY")
HEADERS = {
    "accept": "application/json",
    "content-type": "application/json",
    "authorization": f"Bearer {API_KEY}"
}
# %%
class CharacterInfo(BaseModel):
    image_output_dir: Path
    init_image_id: str
    db_file_name: str
    character_name: str
    target_CSV_name: str
    base_suffix_prompt: str | None = None
    negative_prompt: str | None = None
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
def parse_csv_bool(value: any) -> bool:
    """Safely converts CSV string payloads to python booleans."""
    return str(value).strip().lower() in ['true', '1', 'yes', 't', 'y']
# %%
def node_setup_and_ingest(state: PipelineState) -> PipelineState:
    """Reads CSV, ingests to DB, reverse syncs, and extracts pending prompts."""
    # ... Setup database and ingest ...
    conn = None
    char_info = state.character_info
    if not os.path.exists(char_info.image_output_dir):
        os.makedirs(char_info.image_output_dir)
    try:
        conn = sqlite3.connect(MODULE_BASE_DIR / "db" / char_info.db_file_name)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute('''
               CREATE TABLE IF NOT EXISTS character_configs (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   character_name TEXT UNIQUE,
                   init_image_id TEXT,
                   base_suffix_prompt TEXT,
                   negative_prompt TEXT
               )
           ''')

        cursor.execute('''
               CREATE TABLE IF NOT EXISTS action_prompts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    character_id INTEGER,
                    category TEXT NOT NULL,
                    action_name TEXT NOT NULL,
                    full_positive_prompt TEXT,
                    generated_output_id TEXT DEFAULT '',
                    image_exists BOOLEAN DEFAULT 0,
                    FOREIGN KEY(character_id) REFERENCES character_configs(id),
                    UNIQUE(character_id, category, action_name, full_positive_prompt)
               )
           ''')

        cursor.execute('''
               INSERT OR IGNORE INTO character_configs (character_name, init_image_id, base_suffix_prompt, negative_prompt)
               VALUES (?, ?, ?, ?)
           ''', (char_info.character_name, char_info.init_image_id, char_info.base_suffix_prompt, char_info.negative_prompt))
        conn.commit()
        # SQLite expects a sequence (like a tuple or list) for bindings.
        # ("Milo") without a comma is evaluated by Python purely as a string, not a tuple.
        # Because a string is iterable, SQLite unpacks the 4 letters: 'M', 'i', 'l', 'o'.
        cursor.execute('SELECT id, character_name, negative_prompt, base_suffix_prompt FROM character_configs WHERE character_name = ?', (char_info.character_name,))
        char_config: Any = cursor.fetchone()
        target_csv: Path = MODULE_BASE_DIR / "csv" / char_info.target_CSV_name
        with open(target_csv, mode='r', encoding='utf-8-sig') as file:
            reader = csv.DictReader(file)
            for row in reader:
                category = row.get('Category', '')
                action = row.get('Action Name', '')
                base_prompt = row.get('Base Prompt', '')
                image_exists: bool = parse_csv_bool(row.get('Image Exists', 'False'))
                generated_output_id = row.get('Generated Output ID', '')
                full_positive_prompt = f"{base_prompt} {char_config["base_suffix_prompt"]}"

                # Prepare the search string in Python
                search_pattern = f"%{base_prompt}%"

                cursor.execute(f'''
                           SELECT id FROM action_prompts WHERE character_id = ? AND action_name = ? and full_positive_prompt LIKE ?
                       ''', (char_config["id"], action, search_pattern,))
                if not cursor.fetchone():
                    if not image_exists:
                        cursor.execute('''
                               INSERT INTO action_prompts (character_id, category, action_name, full_positive_prompt, image_exists, generated_output_id)
                               VALUES (?, ?, ?, ?, ?, ?)
                        ''', (char_config["id"], category, action, full_positive_prompt, 0, generated_output_id))
                    elif image_exists.lower() == 'true' or generated_output_id == '':
                        cursor.execute('''
                               INSERT INTO action_prompts (character_id, category, action_name, full_positive_prompt, image_exists, generated_output_id)
                               VALUES (?, ?, ?, ?, ?, ?)
                           ''', (char_config["id"], category, action, full_positive_prompt, 1, generated_output_id))
                    else:
                        continue
                    conn.commit()

        # Extract pending rows to pass to the next node
        cursor = conn.cursor()
        cursor.execute('''
            SELECT id, category, action_name, full_positive_prompt
            FROM action_prompts
            WHERE image_exists = 0
        ''')

        # ❌ Broken: Returns [<sqlite3.Row>, <sqlite3.Row>]
        # pending = cursor.fetchall()

        # ✅ Fixed: Instantly casts the C-structs into a pure Python list of dicts
        pending = [dict(row) for row in cursor.fetchall()]

        # 3. Update the state
        state.pending_prompts = pending
        state.authorization_granted = True
    except Exception as e:
        print(f"⚠️ Exception : {e}")
        state.authorization_granted = False
    finally:
        if conn is not None:
            conn.close()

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
    try:
        conn = sqlite3.connect(MODULE_BASE_DIR / "db" / char_info.db_file_name)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute('''
            SELECT COUNT(*) FROM action_prompts
            WHERE image_exists = 0
            AND character_id = (SELECT id FROM character_configs WHERE character_name = ?)
        ''', (char_info.character_name,))

        pending_rows = cursor.fetchall()
    except Exception as e:
        print(f"An error occurred: {e}")
        return state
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
def format_filename(category, action_name):
    cat_desc = category.split(':', 1)[-1].strip().lower()
    cat_clean = re.sub(r'\s+', '-', cat_desc)

    act_clean = action_name.strip().lower()
    act_clean = re.sub(r'\s+', '-', act_clean)

    return f"{cat_clean}-{act_clean}.png"
# %%
def node_generate_images(state: PipelineState) -> PipelineState:
    """Loops through the pending_prompts state, calls API, downloads, updates DB."""
    char_info: CharacterInfo = state.character_info
    conn = None
    try:
        conn = sqlite3.connect(MODULE_BASE_DIR / "db" / char_info.db_file_name)
        cursor = conn.cursor()
        completed = []

        for prompt_data in state.pending_prompts:
            filename = format_filename(prompt_data.get("category"), prompt_data.get("action_name"))
            output_filepath = char_info.image_output_dir / filename

            # Skip if the image already exists (allows resuming broken batches)
            if os.path.exists(output_filepath):
                print(f"Skipping {filename}, already exists.")
                continue

            print(f"Generating: {filename}...")

            cursor.execute('SELECT base_suffix_prompt, negative_prompt FROM character_configs WHERE character_name = ?', (char_info.character_name,))
            char_config = cursor.fetchone()
            if char_config:
                char_info.base_suffix_prompt = char_config[0]
                char_info.negative_prompt = char_config[1]

            # 1. Dispatch Generation Job (V2 Architecture)

            # The Gemini model wrapper requires negative prompts to be injected directly into the main string
            combined_prompt = f"Positive prompt:\n{prompt_data.get("full_positive_prompt")}\n\nNEGATIVE PROMPT\n{char_info.negative_prompt}"

            # The Generation Service( / v2 / generations):
            # This specific microservice required an architectural rewrite to handle the complex,
            # nested JSON dictionaries (guidance(s), elements) demanded by newer foundation models like Gemini and Phoenix.

            url = "https://cloud.leonardo.ai/api/rest/v2/generations"

            payload = {
                "model": "gemini-2.5-flash-image",
                "public": False,
                "parameters": {
                    "height": 1024,
                    "width": 1024,
                    "prompt_enhance": "OFF",
                    "quantity": 1,  # Replaces num_images
                    # "style_ids": ["111dc692-d470-4eec-b791-3475abac4c46"], # Uncomment if you want to lock to a specific UI preset
                    "prompt": combined_prompt,
                    "guidances": {
                        "image_reference": [
                            {
                                "image": {
                                    "id": char_info.init_image_id,  # Dynamically fed from your SQLite character_configs table
                                    "type": "UPLOADED"
                                },
                                "strength": "MID"  # Replaces the 0.85 weight
                            }
                        ]
                    }
                }
            }

            # Note the updated v2 URL
            response = requests.post(url, json=payload, headers=HEADERS)

            if response.status_code != 200:
                print(f"Failed API Call: {response.text}")
                continue

            data = response.json()

            # --- DYNAMIC V2 PARSING BLOCK ---
            if isinstance(data, list):
                # The API returned an array. We must index into [0] first.
                if len(data) > 0 and 'sdGenerationJob' in data[0]:
                    generation_id = data[0]['sdGenerationJob']['generationId']
                else:
                    print(f"❌ Silent API Error (List format): {data}")
                    continue

            elif isinstance(data, dict):
                # Cascading fallback: Attempt to pull 'sdGenerationJob'.
                # If it's missing (None), instantly fall back to attempting to pull 'generate'.
                # If BOTH are missing, default to an empty dictionary to prevent TypeErrors.
                job_data = data.get('sdGenerationJob') or data.get('generate') or {}

                # Now safely extract the ID from whichever root key succeeded
                generation_id = job_data.get('generationId')

                if generation_id:
                    print(f"✅ Successfully extracted ID: {generation_id}")
                    # Proceed with your database UPDATE logic here
                else:
                    # If we reach this point, the API actually failed or returned an unrecognizable schema
                    print(f"❌ Fatal Extraction Error. Unrecognized schema: {data}")
                    # return {"status": "error"} or handle the LangGraph state failure
            # WARNING: If this is inside a LangGraph node function (and not a for-loop),
            # 'continue' will throw a SyntaxError. You must return your error state instead:
            # return {"status": "error", "errors": ["Leonardo API failed to return an ID"]}
            else:
                print(f"❌ Unknown response type: {type(data)}")
                continue

            # 2. Poll for Completion
            image_url = None

            while True:
                time.sleep(5)
                poll_res = requests.get(f"https://cloud.leonardo.ai/api/rest/v1/generations/{generation_id}", headers=HEADERS)
                status_data = poll_res.json()
                status = status_data['generations_by_pk']['status']

                if status == 'COMPLETE':
                    image_data = status_data['generations_by_pk']['generated_images'][0]
                    image_url = image_data['url']
                    output_image_id = image_data['id']

                    # Save the generated ID to the database safely
                    cursor.execute('''
                                UPDATE action_prompts
                                SET generated_output_id = ?, image_exists = 1
                                WHERE action_name = ? AND character_id = (SELECT id FROM character_configs WHERE character_name = ?)
                            ''', (output_image_id, prompt_data["action_name"], char_info.character_name))
                    conn.commit()
                    break

                elif status == 'FAILED':
                    print(f"⚠️ Generation failed on Leonardo servers for {char_info}")
                    break

            # 3. Download and Save (STRICTLY ENCAPSULATED)
            # This prevents the crash because None evaluates to False here
            if image_url is not None:
                print(f"Downloading active URL for {filename}...")
                img_data = requests.get(image_url).content

                with open(output_filepath, 'wb') as handler:
                    handler.write(img_data)

                print(f"✅ Successfully saved {filename}")

                # Save to DB upon completion, append ID to a completed list
                completed.append(generation_id)
            else:
                print(f"⏭️ Skipping download for {filename} because no image URL was returned.")
                state.authorization_granted = False
                return state
            # Open the image using the OS default viewer
            try:
                img = Image.open(output_filepath)
                img.show()
            except Exception as e:
                state.authorization_granted = False
                print(f"⚠️ Could not open image automatically: {e}")

            # 3. Halt loop and await manual override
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
            print(f"⚠️ Exception occured : {e}")
            return state
    finally:
        if conn is not None:
            conn.close()
    return state
# %%
def node_final_sync(state: PipelineState) -> PipelineState:
    """Writes the final statuses down to the CSV."""
    char_info = state.character_info
    conn = sqlite3.connect(MODULE_BASE_DIR / "db" / char_info.db_file_name)
    # ... execute your pandas sync logic here ...
    target_csv: Path = MODULE_BASE_DIR / "csv" / char_info.target_CSV_name

    if not target_csv.exists():
        print(f"❌ Error: Target CSV file not found at {target_csv}")
        state.authorization_granted = False
        return state

    # 1. Ingest the target CSV into memory
    df_csv = pd.read_csv(target_csv, encoding='utf-8-sig',keep_default_na=False)


    # Ensure the required columns exist before mapping
    if 'Status' not in df_csv.columns:
        df_csv['Status'] = ''
    if 'Generated Output ID' not in df_csv.columns:
        df_csv['Generated Output ID'] = ''

    # 2. Extract the ground truth directly from SQLite
    # We pull every action that successfully received an ID from Leonardo
    query = '''
        SELECT action_name, generated_output_id
        FROM action_prompts
        WHERE generated_output_id != '' AND generated_output_id IS NOT NULL
    '''
    df_db = pd.read_sql_query(query, conn)

    if df_db.empty:
        print("💡 No completed generations found in the database. CSV remains unchanged.")
        state.authorization_granted=False
        return state

    # 3. Create a high-performance mapping dictionary
    # This links the SQLite 'action_name' strictly to the 'generated_output_id'
    id_map = df_db.set_index('action_name')['generated_output_id'].to_dict()

    # 4. Map the IDs onto the CSV DataFrame
    # If a match is found in the DB, it updates the CSV. If not, it keeps its current CSV value.
    df_csv['Generated Output ID'] = df_csv['Action Name'].map(id_map).fillna(df_csv['Generated Output ID'])

    # 5. Apply the conditional update using the newly injected IDs
    target_mask = (df_csv['Generated Output ID'] != '') & (df_csv['Generated Output ID'].notna())
    df_csv.loc[target_mask, 'Status'] = 'Done'
    df_csv.loc[target_mask, 'Image Exists'] = 'True'

    # 6. Atomic File Overwrite Phase
    # Writing to a temp file first prevents complete data loss if the system crashes mid-write
    temp_file = target_csv.with_name(target_csv.name + '.tmp')
    df_csv.to_csv(temp_file, index=False, na_rep='', encoding='utf-8-sig')

    # os.replace handles the swap instantly at the OS level
    temp_file.replace(target_csv)

    affected_rows = df_csv[target_mask].shape[0]
    print(f"💾 Successfully synchronized {affected_rows} completed actions to {target_csv.name}")

    conn.close()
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
initial_payload = PipelineState(
    character_info=CharacterInfo(
        character_name = "Ivy",
        init_image_id = os.getenv("IVY_BASE_IMAGE_ID"),
        db_file_name = "educational_app_persistence.db",
        image_output_dir = MODULE_BASE_DIR / 'images' / 'output' / 'ivy-images',
        target_CSV_name = "ivy_action_prompts.csv"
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
final_state = app.invoke(initial_payload)
# %%
# Build the nested Pydantic objects instead of a dictionary
initial_payload = PipelineState(
    character_info=CharacterInfo(
        character_name = "Milo",
        init_image_id = os.getenv("MILO_BASE_IMAGE_ID"),
        db_file_name = "educational_app_persistence.db",
        image_output_dir = MODULE_BASE_DIR / 'images' / 'output' / 'milo-images',
        target_CSV_name = "milo_action_prompts.csv"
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
final_state = app.invoke(initial_payload)
# %%
