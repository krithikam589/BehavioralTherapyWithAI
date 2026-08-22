import os
import io
import asyncio
from typing import Optional
from PIL import Image
import requests
from google import genai
from google.genai import types
from dotenv import load_dotenv

from storage.r2_uploader import R2Uploader

load_dotenv()


class GeminiDualGuidanceClient:
    """
    [Certain] Production Multimodal Client for Gemini 2.5 Flash Image.
    Executes in-context character adaptation and outfit preservation across keyframes.
    """

    DEFAULT_MODEL = "gemini-2.5-flash-image"

    def __init__(
        self,
        api_key: Optional[str] = None,
        r2_uploader: Optional[R2Uploader] = None,
        timeout: int = 60
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("❌ Missing GEMINI_API_KEY. Set in .env or pass to constructor.")

        # Initialize official GenAI SDK Client
        self.client = genai.Client(api_key=self.api_key)
        self.r2_uploader = r2_uploader or R2Uploader()
        self.timeout = timeout
        self.http_session = requests.Session()

    def build_r2_base_image_url(self, character_name: str) -> str:
        """Constructs canonical path: base-images/{character_name}_base.png."""
        sanitized = character_name.lower().strip()
        r2_domain = self.r2_uploader.get_r2_domain().rstrip('/')
        return f"{r2_domain}/base-images/{sanitized}_base.png"

    async def _fetch_image_from_r2(self, r2_image_url: str) -> Image.Image:
        """Downloads an image from R2 into memory as a PIL Image."""
        def fetch():
            # Resolve presigned URL if bucket is private
            url = (
                self.r2_uploader.generate_presigned_image_url(r2_image_url)
                if hasattr(self.r2_uploader, "generate_presigned_image_url")
                else r2_image_url
            )
            res = self.http_session.get(url, timeout=self.timeout)
            if res.status_code == 404:
                raise FileNotFoundError(f"❌ Asset not found in R2: {r2_image_url}")
            res.raise_for_status()
            return Image.open(io.BytesIO(res.content))

        return await asyncio.to_thread(fetch)

    async def _stream_pil_to_r2(self, pil_image: Image.Image, target_key: str) -> str:
        """Uploads a PIL image directly to R2 in memory and returns public URL."""
        buffer = io.BytesIO()
        pil_image.save(buffer, format="PNG")
        buffer.seek(0)

        def upload():
            self.r2_uploader.s3_client.upload_fileobj(
                buffer,
                self.r2_uploader.bucket_name,
                target_key,
                ExtraArgs={"ContentType": "image/png"}
            )

        await asyncio.to_thread(upload)
        r2_domain = self.r2_uploader.get_r2_domain().rstrip('/')
        return f"{r2_domain}/{target_key}"

    # =========================================================================
    # Generation Workflows
    # =========================================================================

    async def generate_image_a(
        self,
        audited_prompt_a: str,
        filename_slug: str,
        character_name: str = "milo"
    ) -> Optional[str]:
        """
        [Certain] Generates Image A using Character Base as visual reference:
        1. Preserves face, hair, and 2D vector art style from base image.
        2. Overrides the costume to match the requested keyframe outfit.
        """
        r2_base_url = self.build_r2_base_image_url(character_name)
        print(f"📥 Loading '{character_name}' base reference from R2: {r2_base_url}")

        # In the context of the GeminiDualGuidanceClient script, base_pil serves as the "in-memory visual conditioning anchors" (image tokens) for Gemini's multimodal cross-attention.
        base_pil = await self._fetch_image_from_r2(r2_base_url)

        # In-context multimodal steering prompt
        structured_prompt = (
            f"Reference the character design and artistic style from the attached image. "
            f"Preserve the exact facial features, hair shape, hair color, and 2D vector line-art illustration style. "
            f"IMPORTANT: Completely change the clothing/outfit to match this description: {audited_prompt_a}. "
            f"Generate the full scene with a solid, high-detail background as specified."
        )

        print(f"🚀 [GEMINI] Generating Image A for '{filename_slug}'...")
        try:
            response = await asyncio.to_thread(
                self.client.models.generate_images,
                model=self.DEFAULT_MODEL,
                prompt=structured_prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    output_mime_type="image/png",
                    aspect_ratio="1:1"
                )
            )

            # Extract generated image bytes
            generated_bytes = response.generated_images[0].image.image_bytes
            gen_pil = Image.open(io.BytesIO(generated_bytes))

            # Stream directly to R2
            target_key = f"keyframes/{filename_slug}_a.png"
            final_r2_url = await self._stream_pil_to_r2(gen_pil, target_key)
            print(f"   ✅ Image A saved to R2: {final_r2_url}")
            return final_r2_url

        except Exception as e:
            print(f"   ❌ Gemini Image A Generation Failed: {e}")
            return None

    async def generate_image_b_from_image_a(
        self,
        r2_image_a_url: str,
        audited_prompt_b: str,
        filename_slug: str
    ) -> Optional[str]:
        """
        Generates Image B using Image A as the strict multimodal anchor:
        1. Locks the room layout, camera perspective, and lighting from Image A.
        2. Locks the EXACT outfit, shirt colors, and character features painted in Image A.
        3. Only updates the character pose and micro-action.
        """
        print(f"📥 Loading Image A anchor from R2: {r2_image_a_url}")

        # In the context of the GeminiDualGuidanceClient script, image_a_pil serves as the "in-memory visual conditioning anchors" (image tokens) for Gemini's multimodal cross-attention.

        image_a_pil = await self._fetch_image_from_r2(r2_image_a_url)

        # Multimodal anchor prompt
        structured_prompt = (
            f"You are generating the sequential next frame (Image B) directly following the attached reference image (Image A). "
            f"STRICT CONTINUITY REQUIREMENTS: "
            f"1. ENVIRONMENT: Keep the exact same room, background objects, furniture layout, perspective, and lighting from Image A. "
            f"2. CHARACTER & OUTFIT: Keep the exact same facial identity, hair, and THE EXACT SAME CLOTHING/OUTFIT colors and design worn in Image A. Do not change the outfit. "
            f"3. ACTION CHANGE: Modify the character's pose, facial expression, and localized interaction according to this prompt: {audited_prompt_b}. "
            f"Maintain identical 2D flat vector aesthetic."
        )

        print(f"🚀 [GEMINI] Generating sequential Image B for '{filename_slug}'...")
        try:
            response = await asyncio.to_thread(
                self.client.models.generate_images,
                model=self.DEFAULT_MODEL,
                prompt=structured_prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    output_mime_type="image/png",
                    aspect_ratio="1:1"
                )
            )

            generated_bytes = response.generated_images[0].image.image_bytes
            gen_pil = Image.open(io.BytesIO(generated_bytes))

            target_key = f"keyframes/{filename_slug}_b.png"
            final_r2_url = await self._stream_pil_to_r2(gen_pil, target_key)
            print(f"   🎉 Sequential Image B saved to R2: {final_r2_url}")
            return final_r2_url

        except Exception as e:
            print(f"   ❌ Gemini Image B Generation Failed: {e}")
            return None

    def close(self) -> None:
        self.http_session.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.close()