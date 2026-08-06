import os
import re
import csv
import math
import sqlite3
from pathlib import Path
from typing import Optional, Dict, Any, List
from collections import Counter
from difflib import SequenceMatcher
from urllib.parse import urlparse


def get_project_root(landmark: str = ".env") -> Path:
    """
    Traverses upward from the current file location until it finds
    the project root marked by a landmark file/folder.
    """
    current_path = Path(__file__).resolve().parent
    for parent in [current_path] + list(current_path.parents):
        if (parent / landmark).exists():
            return parent
    # Fallback to current file's parent if no landmark is found
    return current_path


def extract_filename(raw_image_ref: str) -> str:
    """
    Extracts a clean filename from a raw image reference string,
    stripping out S3/R2 domain structures, query parameters, and URL fragments.
    """
    if not raw_image_ref:
        return ""

    # 1. Parse URL to strip query parameters (?X-Amz=...) and fragments (#...)
    parsed_path = urlparse(raw_image_ref).path

    # 2. Use pathlib to cleanly extract the file name from the path
    filename = Path(parsed_path).name

    return filename

def format_filename(category: str, action_name: str) -> str:
    """
    Standardizes the naming convention by transforming categories and action names
    into url-friendly, lowercase, dash-separated PNG filenames.
    """
    cat_desc = category.split(':', 1)[-1].strip().lower()
    cat_clean = re.sub(r'\s+', '-', cat_desc)

    act_clean = action_name.strip().lower()
    act_clean = re.sub(r'\s+', '-', act_clean)

    return f"{cat_clean}-{act_clean}.png"


def clean_text_to_tokens(text: str) -> set:
    """
    Converts text to lowercase, strips common image extensions, removes engine
    prefixes/suffixes, and filters out boilerplate formatting words.
    """
    if not text:
        return set()

    text = text.lower()

    # 1. Strip standard image extensions (png, jpg, jpeg, webp)
    text = re.sub(r'\.(png|jpe?g|webp)$', '', text)

    # 2. Strip API Model Engine Prefixes (e.g., 'gemini-2.5-flash-image_')
    text = re.sub(r'^(?:gemini|imagen|sd|stable|flux|leonardo)[a-z0-9._-]*?_', '', text)

    # 3. Strip trailing batch index suffixes (e.g., '-0', '_12' at the end)
    text = re.sub(r'[-_]\d+$', '', text)

    # 4. Explicitly convert both underscores and dashes to clean spaces
    text = re.sub(r'[-_]', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)

    # 5. Split into unique words
    tokens = set(text.split())

    # 6. Filter out boilerplate words that contaminate matching metrics
    stop_words = {
        'the', 'a', 'an', 'in', 'on', 'at', 'to', 'for', 'with', 'and', 'is', 'of',
        'full', 'body', 'shot', 'completely', 'centered', 'style', 'illustration',
        'book', 'childrens', 'children', 'single', 'solo', 'portrait', 'background',
        'png', 'jpg', 'jpeg', 'webp', 'pending', 'done', 'image', 'positive', 'prompt', 'canvas', 'wide', 'margin'
    }
    return tokens - stop_words


def calculate_inverse_document_frequencies(db_rows: list) -> dict:
    """
    Precomputes the uniqueness weight (IDF) of every word across the dataset.
    Rare terms scale upwards significantly higher than shared structural words.
    """
    total_documents = len(db_rows)
    word_document_counts = Counter()

    for row in db_rows:
        image_prompt = (
                row.get("full_positive_prompt") or
                row.get("Prompt") or
                row.get("Base Prompt") or
                row.get("description") or ""
        )
        tokens = clean_text_to_tokens(image_prompt)
        for token in tokens:
            word_document_counts[token] += 1

    idf = {}
    for word, count in word_document_counts.items():
        # Prevent division by zero and smooth scaling
        idf[word] = math.log((total_documents + 1) / (count + 1)) + 1.0

    return idf


def calculate_match_confidence_tfidf(filename: str, prompt: str, idf_weights: dict) -> float:
    """
    Calculates the confidence score using TF-IDF token metrics instead of flat binary loops.
    """
    file_tokens = clean_text_to_tokens(filename)
    prompt_tokens = clean_text_to_tokens(prompt)

    if not file_tokens:
        return 0.0

    def stem(word: str) -> str:
        """Applies basic English suffix stripping to uncover linguistic roots."""
        if len(word) > 4:
            if word.endswith('ing'): return word[:-3]
            if word.endswith('ed'): return word[:-2]
            if word.endswith('es'): return word[:-2]
            if word.endswith('s') and not word.endswith('ss'): return word[:-1]
        return word

    def are_tokens_similar(t1: str, t2: str) -> bool:
        """Determines if two tokens share a common root or high structural similarity."""
        if t1 == t2: return True
        s1, s2 = stem(t1), stem(t2)
        if s1 == s2: return True
        if (len(s1) > 3 and len(s2) > 3) and (s1 in s2 or s2 in s1): return True
        if len(t1) > 3 and len(t2) > 3:
            if SequenceMatcher(None, t1, t2).ratio() > 0.8: return True
        return False

    accumulated_row_score = 0.0
    maximum_possible_score = 0.0

    for f_token in file_tokens:
        # Resolve statistical uniqueness weight for this token
        word_weight = idf_weights.get(f_token, 1.0)
        maximum_possible_score += word_weight

        # Check for semantic intersection against target prompt tokens
        for p_token in prompt_tokens:
            if are_tokens_similar(f_token, p_token):
                accumulated_row_score += word_weight
                break

    return accumulated_row_score / maximum_possible_score if maximum_possible_score > 0 else 0.0


def find_best_db_row(filename: str, db_rows: list, idf_weights: dict) -> tuple[Optional[Dict[str, Any]], float]:
    """
    Finds the highest scoring database row using a TF-IDF semantic weight vector.
    Defensively strips out uninitialized metadata entries to prevent structural crashes.
    """
    best_row = None
    highest_score = 0.0

    for row in db_rows:
        category = row.get("Category") or row.get("category")
        action_name = row.get("Action Name") or row.get("action_name")

        # Shield: Drop uninitialized or half-baked records immediately
        if not category or not action_name:
            continue

        # Corrected Column Fallbacks matching your schema layouts
        image_prompt = (
                row.get("full_positive_prompt") or
                row.get("Prompt") or
                row.get("Base Prompt") or
                row.get("description") or
                ""
        )

        score = calculate_match_confidence_tfidf(filename, image_prompt, idf_weights)

        if score > highest_score:
            highest_score = score
            best_row = dict(row)

    return best_row, highest_score


def process_batch_rename(target_folder: Path, db_rows: list, idf_weights: dict, threshold: float = 0.5,
                         dry_run: bool = True):
    """
    Processes directory batch operations, skipping already processed target structures.
    """
    print(f"[{'DRY RUN' if dry_run else 'EXECUTE'}] Initializing batch rename process...")
    seen_destinations = set()
    rename_queue = []

    for file_path in target_folder.iterdir():
        if not file_path.is_file() or file_path.suffix.lower() not in ['.png', '.jpg', '.jpeg']:
            continue

        # Guard: If file matches our output configuration (routine-action-name.ext), skip to prevent infinite loops
        if len(file_path.name.split('-')) >= 3 and file_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
            print(f"ℹ️ Skipping already processed file: '{file_path.name}'")
            continue

        best_match, score = find_best_db_row(file_path.name, db_rows, idf_weights)

        if best_match and score >= threshold:
            category = best_match.get("Category") or best_match.get("category")
            action_name = best_match.get("Action Name") or best_match.get("action_name")

            ideal_new_name = format_filename(category, action_name)
            new_file_path = target_folder / ideal_new_name

            # Collision Prevention Loop
            counter = 1
            while new_file_path in seen_destinations or new_file_path.exists():
                new_file_path = target_folder / f"{new_file_path.stem}_{counter}.png"
                counter += 1

            seen_destinations.add(new_file_path)
            rename_queue.append((file_path, new_file_path, score))
        else:
            print(
                f"⚠️ Rejected: '{file_path.name}' (No matches met the {threshold:.2f} threshold. Max score: {score:.2f})")

    print(f"\n--- Rename Operations Queue ({len(rename_queue)} items) ---")
    for old_path, new_path, score in rename_queue:
        if dry_run:
            print(f"Score [{score:.2f}]: Would rename '{old_path.name}' -> '{new_path.name}'")
        else:
            try:
                os.rename(old_path, new_path)
                print(f"Successfully Renamed: '{old_path.name}' -> '{new_path.name}'")
            except OSError as e:
                print(f"❌ OS Error renaming '{old_path.name}': {e}")


def main(
        images_dir_name: str,
        db_name: str,
        csv_name: str,
        matching_threshold: float = 0.5,
        dry_run: bool = True
):
    """
    Orchestrates the metadata loading sequence, calculates unique corpus weights, and begins renaming.
    """
    target_images_folder = Path(images_dir_name)
    db_path = Path(db_name)
    csv_path = Path(csv_name)

    if not target_images_folder.exists() or not target_images_folder.is_dir():
        print(f"❌ Error: Target images directory '{target_images_folder}' does not exist.")
        return

    loaded_rows: List[Dict[str, Any]] = []

    # Database Loader
    if db_path.exists():
        print(f"🗄️ SQLite database found at: {db_path.name}. Extracting records...")
        try:
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, category, action_name, full_positive_prompt 
                FROM action_prompts
                WHERE category IS NOT NULL AND category != ''
                  AND action_name IS NOT NULL AND action_name != ''
            """)
            loaded_rows = [dict(row) for row in cursor.fetchall()]
            conn.close()
            print(f"✅ Loaded {len(loaded_rows)} clean rows from SQLite.")
        except Exception as e:
            print(f"⚠️ Failed to read from SQLite database: {e}. Falling back...")

    # CSV Loader Fallback
    if not loaded_rows and csv_path.exists():
        print(f"📄 CSV file found at: {csv_path.name}. Extracting records...")
        try:
            with open(csv_path, mode='r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                loaded_rows = [dict(row) for row in reader if row.get("category") or row.get("Category")]
            print(f"✅ Loaded {len(loaded_rows)} rows from CSV.")
        except Exception as e:
            print(f"❌ Failed to read CSV file: {e}")

    if not loaded_rows:
        print("❌ Error: No source metadata targets could be resolved.")
        return

    # 📊 TF-IDF Initialization Step
    print("📈 Precomputing statistical uniqueness weights (IDF) across dataset...")
    idf_weights = calculate_inverse_document_frequencies(loaded_rows)

    # Fire Core Engine Block
    process_batch_rename(
        target_folder=target_images_folder,
        db_rows=loaded_rows,
        idf_weights=idf_weights,
        threshold=matching_threshold,
        dry_run=dry_run
    )


if __name__ == "__main__":
    BASE_DIR = Path(os.getcwd()).resolve().parent
    main(
        images_dir_name=str(BASE_DIR / "images" / "output" / "ivy-images"),
        db_name=str(BASE_DIR / "db" / "educational_app_persistence.db"),
        csv_name=str(BASE_DIR / "csv" / "ivy_action_prompts.csv"),
        matching_threshold=0.6,
        dry_run=True
    )
