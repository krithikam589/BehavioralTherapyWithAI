import json
import os
import time
from typing import Optional, Dict, Any

import requests
from dotenv import load_dotenv

from storage.r2_uploader import R2Uploader

load_dotenv()


class LeonardoDualGuidanceClient:
    """
    [Certain] Production API Client managing transient R2 staging and
    SDXL Dual Guidance (Depth + Character) generations on Leonardo.ai.
    """

    LEONARDO_BASE_URL = os.getenv("LEONARDO_BASE_API_URL")
    BASE_URL_V1 = f"{LEONARDO_BASE_URL}/v1"
    BASE_URL_V2 = f"{LEONARDO_BASE_URL}/v2"

    # ✅ USE: Leonardo Diffusion XL (Fully ControlNet & Character Reference compatible)
    DEFAULT_SDXL_MODEL_ID = "1e60896f-3c26-4296-8ecc-53e2afecc132"

    def __init__(
            self,
            api_key: Optional[str] = None,
            r2_uploader: Optional[R2Uploader] = None,
            timeout: int = 45
    ) -> None:
        self.api_key = api_key or os.getenv("LEONARDO_API_KEY")
        if not self.api_key:
            raise ValueError("❌ Missing LEONARDO_API_KEY in environment or constructor.")

        self.r2_uploader = r2_uploader or R2Uploader()
        self.timeout = timeout

        # Persistent session connection pool
        self.session = requests.Session()
        self.session.headers.update({
            "accept": "application/json",
            "content-type": "application/json",
            "authorization": f"Bearer {self.api_key}"
        })
        self.DEFAULT_SDXL_MODEL_ID = self.get_verified_sdxl_model_id()

    def get_verified_sdxl_model_id(self) -> str:
        """
        Fetches the first active SDXL model ID dynamically from Leonardo API.
        Case-insensitive, resilient SDXL model resolver.
        """
        try:
            res = self._get("/platformModels")
            models = res.get("custom_models", [])
            print(f"\n--- TOTAL MODELS FOUND: {len(models)} ---")
            #for m in models:
                # print(f"Name: {m.get('name')!r:<35} | sdVersion: {m.get('sdVersion')!r:<12} | ID: {m.get('id')}")
                #print(m)
            print(f"\n-----------------------------------------\n")
            # Priority 1: Match Leonardo Diffusion XL / SDXL
            for m in models:
                name = str(m.get("name", "")).strip().lower()
                if "leonardo diffusion xl" == name:
                    model_id = str(m.get("id"))
                    print(f"✅ FOUND MATCH: Name: {m.get('name')} | ID: {model_id}")
                    return model_id

            # Priority 2: Any active SDXL model
            for m in models:
                name = str(m.get("name", "")).strip().lower()
                if "sdxl" in name:
                    model_id = str(m.get("id"))
                    print(f"✅ FALLBACK TO FIRST SDXL: Name: {m.get('name')} | ID: {model_id}")
                    return model_id
        except (requests.RequestException, KeyError, ValueError) as err:
            print(f"❌ Failed to resolve dynamic platform models: {err}")

        # Priority 3: Hardcoded fallback if API returns no matches
        print("⚠️ No SDXL models matched dynamically. Falling back to default Base SDXL ID.")
        return self.DEFAULT_SDXL_MODEL_ID

    def _post(self, endpoint: str, payload: Dict[str, Any], version: str = 'v1') -> Dict[str, Any]:
        """Centralized HTTP dispatcher with status check and error tracing."""
        url = f"{self.LEONARDO_BASE_URL}/{version}/{endpoint.lstrip('/')}"
        response: Any = None
        try:
            response = self.session.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as err:
            print(f"❌ Leonardo API HTTP Error [{response.status_code}] at {url}: {response.text}")
            raise err
        except requests.exceptions.RequestException as req_err:
            print(f"❌ Network failure at {url}: {req_err}")
            raise req_err

    def _get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Centralized GET dispatcher using the client's persistent session."""
        url = f"{self.BASE_URL_V1}/{endpoint.lstrip('/')}"
        response: Any = None
        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as err:
            print(f"❌ Leonardo API HTTP Error [{response.status_code}] at {url}: {response.text}")
            raise err
        except requests.exceptions.RequestException as req_err:
            print(f"❌ Network failure at {url}: {req_err}")
            raise req_err

    def poll_generation_completion(
            self,
            generation_id: str,
            max_polls: int = 30,
            poll_interval: int = 10,
            context_name: str = "asset"
    ) -> Optional[str]:
        """
        [Certain] Polls Leonardo's GET /generations/{generation_id} endpoint until completion.

        Args:
            generation_id: The Leonardo generationId returned from dispatch.
            max_polls: Maximum retry attempts before timing out (Default: 30 = 300s).
            poll_interval: Seconds to sleep between polling requests (Default: 10s).
            context_name: Identifier for logs (e.g. filename_slug or character_name).

        Returns:
            Optional[str]: The CDN URL of the generated image if COMPLETE, else None.
        """
        print(f"⏳ Polling Leonardo generation '{generation_id}' for [{context_name}]...")

        for attempt in range(1, max_polls + 1):
            time.sleep(poll_interval)

            try:
                poll_data = self._get(f"/generations/{generation_id}")
            except Exception as e:
                print(f"   ⚠️ Polling attempt {attempt}/{max_polls} failed with network error: {e}")
                continue

            generations: Any = poll_data.get("generations_by_pk")
            if not generations:
                print(f"   ⚠️ Malformed response payload for generation ID: {generation_id}")
                continue

            status = generations.get("status")

            if status == "COMPLETE":
                images = generations.get("generated_images", [])
                if images and "url" in images[0]:
                    image_url = images[0]["url"]
                    print(f"   ✅ Generation COMPLETE for [{context_name}] after {attempt * poll_interval}s.")
                    return image_url
                print(f"   ❌ Generation marked COMPLETE but no image URLs found for [{context_name}].")
                return None

            elif status == "FAILED":
                print(f"   ❌ Leonardo server reported generation FAILED for [{context_name}].")
                return None

            else:
                print(f"   [PROCESSING] Status: {status}... (Attempt {attempt}/{max_polls})")

        print(f"   ❌ Generation timed out after {max_polls * poll_interval}s for [{context_name}].")
        return None

    def build_r2_base_image_url(self, character_name: str) -> str:
        """Constructs canonical path: base-images/{character_name}_base.png."""
        sanitized = character_name.lower().strip()
        r2_domain = self.r2_uploader.get_r2_domain().rstrip('/')
        return f"{r2_domain}/base-images/{sanitized}_base.png"

    def stage_r2_image_to_leonardo(self, r2_image_url: str) -> str:
        """
        [Certain] Downloads asset binary from Cloudflare R2 (handling presigning)
        and uploads directly to Leonardo's presigned S3 staging slot to acquire a transient initImageId.
        """
        # Step 1: Resolve presigned URL if required for private R2 access
        fetch_url = (
            self.r2_uploader.generate_presigned_image_url(r2_image_url)
            if hasattr(self.r2_uploader, "generate_presigned_image_url")
            else r2_image_url
        )

        img_res = requests.get(fetch_url, timeout=self.timeout)
        if img_res.status_code == 404:
            raise FileNotFoundError(f"❌ Image asset not found in R2: {r2_image_url}")
        img_res.raise_for_status()
        image_bytes = img_res.content

        # Step 2: Request presigned upload slot from Leonardo V1
        init_res = self._post("/init-image", {"extension": "png"})
        upload_data = init_res["uploadInitImage"]

        image_id = upload_data["id"]
        upload_url = upload_data["url"]
        fields = json.loads(upload_data["fields"]) if isinstance(upload_data["fields"], str) else upload_data["fields"]

        # Step 3: Stream bytes to Leonardo's S3 bucket (raw request to bypass bearer auth collision)
        files = {"file": image_bytes}
        s3_res = requests.post(upload_url, data=fields, files=files, timeout=self.timeout)
        s3_res.raise_for_status()

        return image_id

    def generate_image_a(
        self,
        audited_prompt_a: str,
        character_name: str = "milo",
        model_id: Optional[str] = None
    ) -> str:
        """
        [Certain] Generates Image A:
        1. Character Reference from {character_name}_base.png (w=0.68)
        2. Allows prompt to override the character's active outfit cleanly.
        """
        r2_base_url = self.build_r2_base_image_url(character_name)
        print(f"☁️ Staging Base Reference for '{character_name}' from R2: {r2_base_url}")
        transient_base_id = self.stage_r2_image_to_leonardo(r2_base_url)

        payload = {
            "modelId": model_id or self.DEFAULT_SDXL_MODEL_ID,
            "prompt": audited_prompt_a,
            "width": 1024,
            "height": 1024,
            "num_images": 1,
            "controlnets": [
                {
                    # Character Identity from Base Asset (Weight lowered to allow outfit override)
                    "initImageId": transient_base_id,
                    "initImageType": "UPLOADED",
                    "preprocessorId": 133,  # Character Reference Preprocessor
                    "weight": 0.68,
                    #"strengthType": "Mid"
                }
            ]
        }
        if not model_id:
            print(f"🚀 Dispatching Generation Image A on SDXL... {self.DEFAULT_SDXL_MODEL_ID}")
        else:
            print(f"🚀 Dispatching Generation Image A on SDXL... {model_id}")

        res = self._post("/generations", payload)
        generation_id = res["sdGenerationJob"]["generationId"]
        print(f"🎉 Image A queued successfully. ID: {generation_id}")
        return generation_id

    def generate_image_b_from_image_a(
        self,
        r2_image_a_url: str,
        audited_prompt_b: str,
        model_id: Optional[str] = None
    ) -> str:
        """
        [Certain] Generates Image B:
        1. DEPTH (preprocessorId: 67, w=0.65) from Image A -> Locks background/room geometry.
        2. CHARACTER (preprocessorId: 133, w=0.85) from Image A -> Locks new outfit & face directly from Image A.
        Base image is bypassed completely.
        """
        print(f"☁️ Staging Image A from R2 for Dual Guidance (Depth + Outfit Lock): {r2_image_a_url}")
        transient_image_a_id = self.stage_r2_image_to_leonardo(r2_image_a_url)

        payload = {
            "modelId": model_id or self.DEFAULT_SDXL_MODEL_ID,
            "prompt": audited_prompt_b,
            "width": 1024,
            "height": 1024,
            "num_images": 1,
            "controlnets": [
                {
                    # 1. DEPTH LOCK: Preserves camera angle, furniture, and room layout from Image A
                    "initImageId": transient_image_a_id,
                    "initImageType": "UPLOADED",
                    "preprocessorId": 67,  # Depth Map Preprocessor
                    "weight": 0.65,
                    #"strengthType": "Mid"
                },
                {
                    # 2. CHARACTER & OUTFIT LOCK: Inherits the exact new costume & face painted in Image A
                    "initImageId": transient_image_a_id,
                    "initImageType": "UPLOADED",
                    "preprocessorId": 133,  # Character Reference Preprocessor
                    "weight": 0.85,
                    #"strengthType": "High"
                }
            ]
        }
        print(f"🚀 Dispatching Dual-Guidance Generation Image B (Direct Image A Conditioning)...")
        res = self._post("/generations", payload, "v1")
        generation_id = res["sdGenerationJob"]["generationId"]
        print(f"🎉 Image B queued successfully. ID: {generation_id}")
        return generation_id

    def close(self) -> None:
        """Closes the underlying HTTP connection pool."""
        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
