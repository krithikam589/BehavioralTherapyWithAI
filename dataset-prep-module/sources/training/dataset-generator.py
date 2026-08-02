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

# Load API key from .env file
load_dotenv()
API_KEY = os.getenv("LEONARDO_API_KEY")

# 1. Dynamically anchor the project root regardless of execution context
# __file__ is the current script. resolve() gets absolute path. parent gets the dir. parent again goes up one level.
BASE_DIR = Path(__file__).resolve().parent.parent

# 2. Construct absolute paths using the '/' operator provided by pathlib
DB_FILE_NAME = BASE_DIR /'db' / 'educational_app_persistence.db'
#CSV_FILE = BASE_DIR / 'csv' / 'ivy_action_prompts.csv'
CSV_FILE = BASE_DIR / 'csv' / 'milo_action_prompts.csv'
OUTPUT_DIR = BASE_DIR / 'images' / 'output'

# Ensures the output directory physically exists before the API loop hits it
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "accept": "application/json",
    "content-type": "application/json",
    "authorization": f"Bearer {API_KEY}"
}

# New Character Details for this run
CHARACTER_NAME = "Milo"
#INIT_IMAGE_ID = "8c90397d-883f-4b66-9ae8-46c7292fb936" # The ID of the girl reference image you uploaded
INIT_IMAGE_ID = "f78ca795-7988-4a27-bfdb-a56265e0a6b1" # The ID of the boy reference image you uploaded
BASE_SUFFIX = "Minimalist 2D flat vector illustration, thick black cel-shaded outlines. Pink color frock, hairband and girly shoes. Pure solid white background. High contrast, simple geometric shapes, educational illustration."
NEGATIVE_PROMPT = "3D, gradients, shadows, detailed background, clutter, textures, multiple characters, grid, turnaround sheet, overlapping limbs, realistic proportions, transparency."
# =================================================

def setup_database_and_ingest():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    conn = sqlite3.connect(DB_FILE_NAME)
    cursor = conn.cursor()

    # 1. Create Tables
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS character_configs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            character_name TEXT UNIQUE,
            init_image_id TEXT,
            base_suffix TEXT,
            negative_prompt TEXT
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS action_prompts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            character_id INTEGER,
            category TEXT,
            action_name TEXT,
            full_positive_prompt TEXT,
            generated_output_id TEXT, 
            FOREIGN KEY(character_id) REFERENCES character_configs(id)
        )
    ''')

    # 2. Insert Character
    cursor.execute('''
        INSERT OR IGNORE INTO character_configs (character_name, init_image_id, base_suffix, negative_prompt)
        VALUES (?, ?, ?, ?)
    ''', (CHARACTER_NAME, INIT_IMAGE_ID, BASE_SUFFIX, NEGATIVE_PROMPT))

    cursor.execute('SELECT id FROM character_configs WHERE character_name = ?', (CHARACTER_NAME,))
    char_id = cursor.fetchone()[0]

    # 3. Read CSV and populate SQLite (Ingestion ONLY)
    with open(CSV_FILE, mode='r', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        for row in reader:
            category = row.get('Category', '')
            action = row.get('Action Name', '')
            base_prompt = row.get('Base Prompt', '')
            status = row.get('Status', '')

            full_positive = f"{base_prompt} {BASE_SUFFIX}"

            if status != 'Done':
                cursor.execute('''
                    SELECT id FROM action_prompts WHERE character_id = ? AND action_name = ?
                ''', (char_id, action))
                if not cursor.fetchone():
                    cursor.execute('''
                        INSERT INTO action_prompts (character_id, category, action_name, full_positive_prompt)
                        VALUES (?, ?, ?, ?)
                    ''', (char_id, category, action, full_positive))

    conn.commit()
    return conn


def sync_csv_to_database(db_conn, current_character_name):
    if not CSV_FILE.exists():
        print(f"❌ Error: Target CSV file not found at {CSV_FILE}")
        return

    df_csv = pd.read_csv(CSV_FILE)

    if 'generated_output_id' not in df_csv.columns:
        print("⚠️ 'generated_output_id' column missing from CSV. Nothing to sync.")
        return

    valid_ids_mask = (df_csv['generated_output_id'].notna()) & (df_csv['generated_output_id'] != '')
    df_valid = df_csv[valid_ids_mask]

    if df_valid.empty:
        print("💡 No completed IDs found in the CSV. Database remains unchanged.")
        return

    cursor = db_conn.cursor()
    updates_made = 0

    update_query = '''
        UPDATE action_prompts 
        SET generated_output_id = ? 
        WHERE action_name = ? 
          AND character_id = (SELECT id FROM character_configs WHERE character_name = ?)
          AND (generated_output_id = '' OR generated_output_id IS NULL)
    '''

    for index, row in df_valid.iterrows():
        action_name = row['Action Name']
        gen_id = row['generated_output_id']

        cursor.execute(update_query, (gen_id, action_name, current_character_name))

        if cursor.rowcount > 0:
            updates_made += cursor.rowcount

    db_conn.commit()
    if updates_made > 0:
        print(f"🔄 Reverse Sync Complete: Restored {updates_made} missing IDs from CSV back into SQLite.")


def format_filename(category, action_name):
    cat_desc = category.split(':', 1)[-1].strip().lower()
    cat_clean = re.sub(r'\s+', '-', cat_desc)

    act_clean = action_name.strip().lower()
    act_clean = re.sub(r'\s+', '-', act_clean)

    return f"{cat_clean}-{act_clean}.png"

def pre_flight_token_check(conn):
    cursor = conn.cursor()

    cursor.execute('''
        SELECT COUNT(*) FROM action_prompts 
        WHERE (generated_output_id IS NULL OR generated_output_id = '')
        AND character_id = (SELECT id FROM character_configs WHERE character_name = ?)
    ''', (CHARACTER_NAME,))

    pending_rows = cursor.fetchone()[0]

    if pending_rows == 0:
        print("\n✅ All database rows have generated output IDs. Nothing to run.")
        return False

    # Standard SDXL + Character Reference cost is usually 16 tokens.
    ESTIMATED_COST_PER_IMAGE = 16
    total_estimated_cost = pending_rows * ESTIMATED_COST_PER_IMAGE

    # 2. Query Leonardo API for your current token balance
    try:
        res = requests.get("https://cloud.leonardo.ai/api/rest/v1/me", headers=HEADERS)
        if res.status_code == 200:
            data = res.json()

            user_details = data.get('user_details', [])

            if user_details and isinstance(user_details, list):
                details_dict = user_details[0]

                # Explicitly target the primary image generation pool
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

    # 3. Halt Execution and Request Manual Override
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
        return True
    else:
        print("\n🛑 Execution aborted by user. No tokens spent.")
        return False

# Update your function signature to accept the active SQLite connection
def sync_generation_status_to_csv(db_conn):
    if not CSV_FILE.exists():
        print(f"❌ Error: Target CSV file not found at {CSV_FILE}")
        return

    # 1. Ingest the target CSV into memory
    df_csv = pd.read_csv(CSV_FILE)

    # Ensure the required columns exist before mapping
    if 'Status' not in df_csv.columns:
        df_csv['Status'] = ''
    if 'generated_output_id' not in df_csv.columns:
        df_csv['generated_output_id'] = ''

    # 2. Extract the ground truth directly from SQLite
    # We pull every action that successfully received an ID from Leonardo
    query = '''
        SELECT action_name, generated_output_id 
        FROM action_prompts 
        WHERE generated_output_id != '' AND generated_output_id IS NOT NULL
    '''
    df_db = pd.read_sql_query(query, db_conn)

    if df_db.empty:
        print("💡 No completed generations found in the database. CSV remains unchanged.")
        return

    # 3. Create a high-performance mapping dictionary
    # This links the SQLite 'action_name' strictly to the 'generated_output_id'
    id_map = df_db.set_index('action_name')['generated_output_id'].to_dict()

    # 4. Map the IDs onto the CSV DataFrame
    # If a match is found in the DB, it updates the CSV. If not, it keeps its current CSV value.
    df_csv['generated_output_id'] = df_csv['Action Name'].map(id_map).fillna(df_csv['generated_output_id'])

    # 5. Apply the conditional update using the newly injected IDs
    target_mask = (df_csv['generated_output_id'] != '') & (df_csv['generated_output_id'].notna())
    df_csv.loc[target_mask, 'Status'] = 'Done'

    # 6. Atomic File Overwrite Phase
    # Writing to a temp file first prevents complete data loss if the system crashes mid-write
    temp_file = CSV_FILE.with_name(CSV_FILE.name + '.tmp')
    df_csv.to_csv(temp_file, index=False, encoding='utf-8-sig')

    # os.replace handles the swap instantly at the OS level
    temp_file.replace(CSV_FILE)

    affected_rows = df_csv[target_mask].shape[0]
    print(f"💾 Successfully synchronized {affected_rows} completed actions to {CSV_FILE.name}")

def generate_and_download_images(conn):
    cursor = conn.cursor()

    # Join tables to get all necessary generation data
    cursor.execute('''
        SELECT a.category, a.action_name, a.full_positive_prompt, 
               c.negative_prompt, c.init_image_id
        FROM action_prompts a
        JOIN character_configs c ON a.character_id = c.id
        WHERE c.character_name = ? AND (a.generated_output_id IS NULL OR a.generated_output_id = '')
    ''', (CHARACTER_NAME,))

    rows = cursor.fetchall()
    for category, action_name, full_positive, negative, init_image_id in rows:
        filename = format_filename(category, action_name)
        filepath = os.path.join(OUTPUT_DIR, filename)

        # Skip if image already exists (allows resuming broken batches)
        if os.path.exists(filepath):
            print(f"Skipping {filename}, already exists.")
            continue

        print(f"Generating: {filename}...")

        # 1. Dispatch Generation Job (V2 Architecture)

        # The Gemini model wrapper requires negative prompts to be injected directly into the main string
        combined_prompt = f"Positive prompt:\n{full_positive}\n\nNEGATIVE PROMPT\n{negative}"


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
                                "id": init_image_id,  # Dynamically fed from your SQLite character_configs table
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
            # The API returned a standard dictionary.
            if 'sdGenerationJob' in data:
                generation_id = data['sdGenerationJob']['generationId']
            else:
                print(f"❌ Silent API Error (Dict format): {data}")
                continue
        else:
            print(f"❌ Unknown response type: {type(data)}")
            continue

        # 2. Poll for Completion
        image_url = None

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

                # Save the generated ID to the database safely
                cursor.execute('''
                            UPDATE action_prompts 
                            SET generated_output_id = ? 
                            WHERE action_name = ? AND character_id = (SELECT id FROM character_configs WHERE character_name = ?)
                        ''', (output_image_id, action_name, CHARACTER_NAME))
                conn.commit()
                break

            elif status == 'FAILED':
                print(f"⚠️ Generation failed on Leonardo servers for {action_name}")
                break

        # 3. Download and Save (STRICTLY ENCAPSULATED)
        # This prevents the crash because None evaluates to False here
        if image_url is not None:
            print(f"Downloading active URL for {filename}...")
            img_data = requests.get(image_url).content

            with open(filepath, 'wb') as handler:
                handler.write(img_data)

            print(f"✅ Successfully saved {filename}")
        else:
            print(f"⏭️ Skipping download for {filename} because no image URL was returned.")

        # --- NEW VERIFICATION INTERCEPT ---

        # 1. Fetch updated token balance safely
        try:
            res = requests.get("https://cloud.leonardo.ai/api/rest/v1/me", headers=HEADERS)
            if res.status_code == 200:
                data = res.json()

                user_details = data.get('user_details', [])

                if user_details and isinstance(user_details, list):
                    details_dict = user_details[0]

                    # Explicitly target the primary image generation pool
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

        # 2. Open the image using the OS default viewer
        try:
            img = Image.open(filepath)
            img.show()
        except Exception as e:
            print(f"⚠️ Could not open image automatically: {e}")

        # 3. Halt loop and await manual override
        print("-" * 50)
        user_input = input("Press ENTER to generate the next action, or type 'Q' to quit: ")
        if user_input.strip().upper() == 'Q':
            print("\n🛑 Automation loop terminated by user.")
            break
        print("\n🚀 Initiating next prompt...")
        print("-" * 50)

if __name__ == "__main__":
    # 1. Prepare the database with pending prompts
    db_conn = setup_database_and_ingest()

    # 2. Execute the API calls (saving output IDs to SQLite as they finish)
    if pre_flight_token_check(db_conn):
        generate_and_download_images(db_conn)
        print("Dataset generation complete.")
        # 3. Finally, sync the completed SQLite states back down to your master CSV
        sync_generation_status_to_csv(db_conn)
    db_conn.close()
    print("Pipeline fully terminated.")