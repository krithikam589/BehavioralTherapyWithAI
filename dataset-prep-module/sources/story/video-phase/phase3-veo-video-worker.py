import base64
import os
import time
from pathlib import Path

import psycopg
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from psycopg.rows import dict_row

from db.common_db_utils import CommonDBUtils
from storage.r2_uploader import R2Uploader
from utility.utility_functions import get_project_root, extract_filename

load_dotenv()

PROJECT_ROOT = get_project_root()
DB_URI = CommonDBUtils().get_db_uri()
r2_uploader = R2Uploader()

GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")

# Supported Vertex AI Regions & Model Candidates for Dual-Axis Probing
GCP_LOCATION_CANDIDATES = [
    os.getenv("GCP_LOCATION", "us-central1"),
    "us-east4",
    "europe-west4"
]

VEO_MODEL_CANDIDATES = [
    os.getenv("VEO_MODEL", "veo-2.0-generate-001"),
    "veo-2.0-generate",
    "veo-2.0-generate-exp"
]


def validate_and_normalize_gcp_credentials() -> str:
    """
    Validates and converts GOOGLE_APPLICATION_CREDENTIALS into an absolute path,
    preventing working directory drift and catching typos before SDK initialization.
    """
    raw_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if not raw_path:
        raise ValueError("❌ Missing GOOGLE_APPLICATION_CREDENTIALS in environment variables.")

    key_path = Path(raw_path)
    if not key_path.is_absolute():
        key_path = (PROJECT_ROOT / key_path).resolve()

    if not key_path.exists():
        raise FileNotFoundError(f"❌ GCP Service Account Key not found at resolved path: '{key_path}'.")

    abs_path_str = str(key_path)
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = abs_path_str
    return abs_path_str


def get_vertex_client(location: str) -> genai.Client:
    """
    Initializes and returns the official Google GenAI client configured for Vertex AI
    targeting a specific regional location.
    """
    validate_and_normalize_gcp_credentials()
    if not GCP_PROJECT_ID:
        raise ValueError("❌ Missing GCP_PROJECT_ID in environment variables.")

    return genai.Client(
        vertexai=True,
        project=GCP_PROJECT_ID,
        location=location
    )


def normalize_to_bytes(raw_payload) -> bytes:
    """
    Defensively coerces SDK video payload variants (base64 str, bytearray, bytes)
    into a strict Python 'bytes' object to guarantee safe file I/O operations.
    """
    if raw_payload is None:
        raise ValueError("Payload is None.")

    if isinstance(raw_payload, bytes):
        return raw_payload
    elif isinstance(raw_payload, bytearray):
        return bytes(raw_payload)
    elif isinstance(raw_payload, str):
        clean_str = raw_payload.strip()
        if clean_str.startswith("data:video") and "," in clean_str:
            clean_str = clean_str.split(",", 1)[1]
        try:
            return base64.b64decode(clean_str)
        except Exception as e:
            raise ValueError(f"String payload is not valid base64: {e}")
    elif hasattr(raw_payload, "read"):
        return raw_payload.read()
    else:
        try:
            return bytes(raw_payload)
        except Exception as e:
            raise TypeError(f"Unable to normalize object of type '{type(raw_payload)}' to bytes: {e}")


def process_keyframes_with_veo():
    """
    Fetches 'image_ready' keyframes and submits I2V video tasks to Google Veo on Vertex AI
    using the official google-genai SDK, probing regions and model aliases on 404 access masks.
    """
    print("🗄️ Querying database for keyframes awaiting Veo video animation...")
    with psycopg.connect(DB_URI, row_factory=dict_row) as conn:
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT 
                    k.id AS keyframe_id,
                    k.filename_slug,
                    k.r2_leonardo_keyframe_image_url,
                    v.id AS video_id,
                    v.motion_prompt
                FROM claro3l.keyframes k
                JOIN claro3l.videos v ON v.keyframe_id = k.id
                JOIN claro3l.job_statuses js ON k.status_id = js.id
                WHERE js.status_name = 'image_ready' 
                  AND v.r2_veo_video_url IS NULL;
            """)
            jobs = cursor.fetchall()

    if not jobs:
        print("📭 No keyframes awaiting Veo video generation.")
        return

    print(f"🚀 Found {len(jobs)} Veo video task(s) to process.\n")

    for idx, job in enumerate(jobs, start=1):
        kf_id = job["keyframe_id"]
        video_id = job["video_id"]
        slug = job["filename_slug"]
        raw_image_ref = job["r2_leonardo_keyframe_image_url"]
        image_file_name = extract_filename(raw_image_ref)
        raw_motion = job["motion_prompt"]

        r2_domain = r2_uploader.get_r2_domain()

        if not raw_image_ref or r2_domain not in raw_image_ref:
            print(f"   ❌ Invalid image URL for '{slug}::>{image_file_name}'. Skipping.")
            continue

        try:
            presigned_image_url = r2_uploader.generate_presigned_image_url(raw_image_ref)
            print(f"Generate presigned URL for '{image_file_name}': {presigned_image_url}")

            image_res = requests.get(presigned_image_url)
            image_res.raise_for_status()

            input_image = types.Image(
                image_bytes=image_res.content,
                mime_type="image/png" if raw_image_ref.lower().endswith(".png") else "image/jpeg"
            )
        except Exception as e:
            print(f"   ❌ Failed to prepare anchor frame for '{slug}': {e}")
            continue

        constrained_motion_prompt = (
            f"{raw_motion} Static camera, zero camera movement. "
            f"Maintain exact 2D flat vector illustration style. No 3D rendering, no volumetric shading."
        )

        print(f"[{idx}/{len(jobs)}] Submitting Veo I2V task for '{image_file_name}'...")
        print(f"   🎬 Motion Prompt: {constrained_motion_prompt[:80]}...")

        operation = None
        successful_model = None
        successful_client = None

        # Dual-Axis Probing: Regions x Model Aliases to resolve 404 security masks
        for target_location in GCP_LOCATION_CANDIDATES:
            if operation:
                break

            print(f"   🌐 Testing GCP Region: '{target_location}'...")
            try:
                ai_client = get_vertex_client(target_location)
            except Exception as client_err:
                print(f"      ❌ Client init failed for region '{target_location}': {client_err}")
                continue

            for target_model in VEO_MODEL_CANDIDATES:
                try:
                    print(f"      🎯 Attempting model '{target_model}' in region '{target_location}'...")
                    operation = ai_client.models.generate_videos(
                        model=target_model,
                        prompt=constrained_motion_prompt,
                        image=input_image,
                        config=types.GenerateVideosConfig(
                            person_generation="ALLOW_ADULT",
                            aspect_ratio="1:1",
                            duration_seconds=4,
                        ),
                    )
                    successful_model = target_model
                    successful_client = ai_client
                    print(f"   ✅ DISPATCH SUCCESSFUL on Region '{target_location}' using Model '{target_model}'!")
                    break
                except Exception as model_err:
                    err_str = str(model_err)
                    if "404" in err_str or "NOT_FOUND" in err_str:
                        print(
                            f"      ⚠️ Model '{target_model}' @ '{target_location}' returned 404 (Access Mask / Unbound Quota).")
                        continue
                    else:
                        print(f"      ❌ Non-404 API Error on model '{target_model}' @ '{target_location}': {model_err}")
                        break

        if not operation or not successful_model or not successful_client:
            print(f"   ❌ All Veo region/model candidate permutations returned 404 for '{image_file_name}'.")
            print(
                f"   💡 Action Required: Accept Veo terms in GCP Model Garden for project '{GCP_PROJECT_ID}' and verify regional quotas.")
            with psycopg.connect(DB_URI) as fail_conn:
                with fail_conn.cursor() as fail_cursor:
                    fail_cursor.execute("""
                        UPDATE claro3l.keyframes 
                        SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'failed') 
                        WHERE id = %s;
                    """, (kf_id,))
                    fail_conn.commit()
            print("-" * 80)
            break

        try:
            print(f"   ⏳ Veo LRO dispatched via '{successful_model}' (Operation: {operation.name}). Polling...")

            while not operation.done:
                time.sleep(15)
                operation = successful_client.operations.get(operation)
                print("   [PROCESSING] Generating video frames on Vertex AI...")

            result = operation.result
            generated_videos = getattr(result, "generated_videos", None) if result else None

            if isinstance(generated_videos, list) and len(generated_videos) > 0:
                video_obj = generated_videos[0]
                video_container = getattr(video_obj, "video", None)

                raw_bytes_ref = getattr(video_container, "video_bytes", None) if video_container else None
                video_uri: str | None = getattr(video_container, "uri", None) if video_container else None

                temp_mp4_path = f"temp_{slug}.mp4"

                if raw_bytes_ref is not None:
                    binary_video_data = normalize_to_bytes(raw_bytes_ref)
                    print(f"   💾 Extracted inline video bytes ({len(binary_video_data)} bytes)...")
                    with open(temp_mp4_path, "wb") as f:
                        f.write(binary_video_data)

                elif video_uri:
                    print(f"   📥 Downloading video payload from GCS URI: {video_uri}...")
                    v_res = requests.get(video_uri)
                    v_res.raise_for_status()
                    with open(temp_mp4_path, "wb") as f:
                        f.write(v_res.content)
                else:
                    raise ValueError("❌ Vertex AI returned neither 'video_bytes' nor 'uri'.")

                r2_folder = "stories/videos"
                print(f"   ☁️ Uploading MP4 to Cloudflare R2 under '{r2_folder}/'...")
                r2_uploader.upload_image(temp_mp4_path, r2_folder)
                final_r2_video_url = f"{r2_domain}/{r2_folder}/{temp_mp4_path}"

                with psycopg.connect(DB_URI) as update_conn:
                    with update_conn.cursor() as update_cursor:
                        update_cursor.execute("""
                            UPDATE claro3l.videos 
                            SET r2_veo_video_url = %s 
                            WHERE id = %s;
                        """, (final_r2_video_url, video_id))

                        update_cursor.execute("""
                            UPDATE claro3l.keyframes 
                            SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'video_ready') 
                            WHERE id = %s;
                        """, (kf_id,))

                        update_conn.commit()

                if os.path.exists(temp_mp4_path):
                    os.remove(temp_mp4_path)

                print(f"   ✅ Veo Video Successfully Saved & DB Advanced to 'video_ready' for '{image_file_name}'!")
            else:
                print(f"   ❌ Veo returned an empty response object for '{image_file_name}'.")
                with psycopg.connect(DB_URI) as fail_conn:
                    with fail_conn.cursor() as fail_cursor:
                        fail_cursor.execute("""
                            UPDATE claro3l.keyframes 
                            SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'failed') 
                            WHERE id = %s;
                        """, (kf_id,))
                        fail_conn.commit()

        except Exception as e:
            print(f"   ❌ Vertex AI Veo Execution Error on '{image_file_name}': {e}")
            with psycopg.connect(DB_URI) as fail_conn:
                with fail_conn.cursor() as fail_cursor:
                    fail_cursor.execute("""
                        UPDATE claro3l.keyframes 
                        SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'failed') 
                        WHERE id = %s;
                    """, (kf_id,))
                    fail_conn.commit()

        print("-" * 80)
        break


if __name__ == "__main__":
    process_keyframes_with_veo()