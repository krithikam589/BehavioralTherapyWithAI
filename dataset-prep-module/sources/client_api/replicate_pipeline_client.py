import asyncio
import io
import os
from typing import Optional

import replicate
import requests
from dotenv import load_dotenv

from storage.r2_uploader import R2Uploader

load_dotenv()


class ReplicatePipelineClient:
    """
    [Certain] Production Async Client managing fast structural dummy creation (FLUX Schnell),
    ControlNet Depth/Canny pose-locking, and dynamic R2-hosted LoRA injection on Replicate.
    """

    DEFAULT_SCHNELL_MODEL = "black-forest-labs/flux-schnell"
    DEFAULT_CONTROLNET_MODEL = "lucataco/flux-dev-controlnet:1b5c4644a4966c4c017ce8317e1cbcc073c66f443b8118d04dd238383e20bfd4"

    def __init__(
            self,
            api_token: Optional[str] = None,
            r2_uploader: Optional[R2Uploader] = None,
            timeout: int = 60
    ) -> None:
        self.api_token = api_token or os.getenv("REPLICATE_API_TOKEN")
        if not self.api_token:
            raise ValueError("❌ Missing REPLICATE_API_TOKEN. Set in environment or pass to constructor.")

        # Explicitly configure environment token for the Replicate SDK
        os.environ["REPLICATE_API_TOKEN"] = self.api_token

        self.r2_uploader = r2_uploader or R2Uploader()
        self.timeout = timeout

        # Persistent session for downloading intermediate CDN payloads
        self.http_session = requests.Session()

    async def _download_bytes(self, url: str) -> bytes:
        """Downloads external CDN binaries non-blockingly using persistent session pooling."""

        def fetch():
            res = self.http_session.get(url, timeout=self.timeout)
            res.raise_for_status()
            return res.content

        return await asyncio.to_thread(fetch)

    def get_presigned_lora_url(self, r2_lora_key: str, expires_in: int = 3600) -> str:
        """
        [Certain] Generates a short-lived secure presigned URL for a private LoRA 
        stored in Cloudflare R2, allowing Replicate nodes to download the weights.
        """
        return self.r2_uploader.s3_client.generate_presigned_url(
            ClientMethod='get_object',
            Params={'Bucket': self.r2_uploader.bucket_name, 'Key': r2_lora_key},
            ExpiresIn=expires_in
        )

    # =========================================================================
    # High-Performance Pipeline Methods
    # =========================================================================

    async def generate_structural_dummy(
            self,
            action_description: str,
            filename_slug: str,
            aspect_ratio: str = "16:9",
            model_version: Optional[str] = None
    ) -> Optional[str]:
        """
        [Certain] Generates a rapid, low-cost structural dummy image using FLUX Schnell (4-step).
        Uploads directly to Cloudflare R2 under 'poses/' without touching local disk.

        Returns:
            Optional[str]: The permanent R2 URL for the generated pose guide, or None on failure.
        """
        generic_prompt = (
            f"A generic child {action_description}. "
            "Minimalist 2D flat vector illustration, pure solid white background, thick clean black outlines."
        )
        target_model = model_version or self.DEFAULT_SCHNELL_MODEL
        print(f"🚀 [SCHNELL] Generating structural dummy for: '{filename_slug}'...")

        try:
            # 1. Execute fast 4-step generation on Replicate
            output = await asyncio.to_thread(
                replicate.run,
                target_model,
                input={
                    "prompt": generic_prompt,
                    "num_outputs": 1,
                    "aspect_ratio": aspect_ratio,
                    "output_format": "png"
                }
            )

            image_url = output[0] if isinstance(output, list) else str(output)
            if not image_url:
                raise ValueError("Replicate returned an empty image output.")

            # 2. Download binary to memory stream
            image_bytes = await self._download_bytes(image_url)

            # 3. Direct upload to Cloudflare R2 (in-memory buffer)
            r2_folder = "poses"
            target_key = f"{r2_folder}/{filename_slug}.png"

            def upload_stream():
                self.r2_uploader.s3_client.upload_fileobj(
                    io.BytesIO(image_bytes),
                    self.r2_uploader.bucket_name,
                    target_key,
                    ExtraArgs={'ContentType': 'image/png'}
                )

            await asyncio.to_thread(upload_stream)

            r2_domain = self.r2_uploader.get_r2_domain().rstrip('/')
            final_r2_url = f"{r2_domain}/{target_key}"
            print(f"   ✅ [SCHNELL] Structural dummy archived to R2: {final_r2_url}")
            return final_r2_url

        except Exception as e:
            print(f"   ❌ [SCHNELL] Failed generating dummy for '{filename_slug}': {e}")
            return None

    async def generate_controlnet_keyframe(
            self,
            prompt: str,
            control_image_url: str,
            r2_lora_key: str,
            output_filename_slug: str,
            control_type: str = "depth",
            control_strength: float = 0.85,
            lora_scale: float = 0.95,
            aspect_ratio: str = "16:9",
            model_version: Optional[str] = None
    ) -> Optional[str]:
        """
        [Certain] Executes FLUX ControlNet generation locked to a structural pose guide,
        dynamically injecting private R2 LoRA weights for character and style identity.
        Persists final output directly to R2 under 'keyframes/'.

        Returns:
            Optional[str]: The permanent R2 URL for the generated master keyframe.
        """
        # 1. Resolve presigned access to private LoRA on R2
        secure_lora_url = self.get_presigned_lora_url(r2_lora_key)
        target_model = model_version or self.DEFAULT_CONTROLNET_MODEL
        print(f"🚀 [CONTROLNET] Firing ControlNet ({control_type}) + LoRA for: '{output_filename_slug}'...")

        try:
            # 2. Run Replicate FLUX ControlNet pipeline
            output = await asyncio.to_thread(
                replicate.run,
                target_model,
                input={
                    "prompt": prompt,
                    "control_image": control_image_url,
                    "control_type": control_type,
                    "control_strength": control_strength,
                    "hf_lora": secure_lora_url,
                    "lora_scale": lora_scale,
                    "output_format": "png",
                    "aspect_ratio": aspect_ratio
                }
            )

            image_url = output[0] if isinstance(output, list) else str(output)
            if not image_url:
                raise ValueError("Replicate returned an empty keyframe output.")

            # 3. Stream binary directly to R2
            image_bytes = await self._download_bytes(image_url)

            r2_folder = "keyframes"
            target_key = f"{r2_folder}/{output_filename_slug}.png"

            def upload_stream():
                self.r2_uploader.s3_client.upload_fileobj(
                    io.BytesIO(image_bytes),
                    self.r2_uploader.bucket_name,
                    target_key,
                    ExtraArgs={'ContentType': 'image/png'}
                )

            await asyncio.to_thread(upload_stream)

            r2_domain = self.r2_uploader.get_r2_domain().rstrip('/')
            final_r2_url = f"{r2_domain}/{target_key}"
            print(f"   🎉 [CONTROLNET] Master keyframe archived to R2: {final_r2_url}")
            return final_r2_url

        except Exception as e:
            print(f"   ❌ [CONTROLNET] Generation failed for '{output_filename_slug}': {e}")
            return None

    def close(self) -> None:
        """Releases the underlying HTTP connection pool."""
        self.http_session.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.close()