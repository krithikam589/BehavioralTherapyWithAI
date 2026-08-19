import asyncio
import base64
import io
import os
from typing import Optional

import fal_client
import psycopg
import requests
from dotenv import load_dotenv

from storage.r2_uploader import R2Uploader

load_dotenv()


class FalPipelineClient:
    """
    [Certain] Production Async Client managing FLUX inference, ControlNet pose conditioning,
    in-memory R2 streaming, and PostgreSQL state machine updates on Fal.ai.
    """

    DEFAULT_FLUX_LORA_ENDPOINT = "fal-ai/flux-lora"
    DEFAULT_FLUX_SCHNELL_ENDPOINT = "fal-ai/flux/schnell"
    DEFAULT_FLUX_CONTROLNET_ENDPOINT = "fal-ai/flux-general"

    def __init__(
        self,
        fal_key: Optional[str] = None,
        r2_uploader: Optional[R2Uploader] = None,
        timeout: int = 60
    ) -> None:
        self.fal_key = fal_key or os.getenv("FAL_KEY")
        if not self.fal_key:
            raise ValueError("❌ Missing FAL_KEY. Set in environment or pass to constructor.")

        # Ensure environment key is pinned for fal_client SDK
        os.environ["FAL_KEY"] = self.fal_key

        self.r2_uploader = r2_uploader or R2Uploader()
        self.timeout = timeout
        self.http_session = requests.Session()

    def get_presigned_lora_url(self, r2_lora_key: str, expires_in: int = 3600) -> str:
        """
        [Certain] Generates a secure presigned GET URL for private LoRA weights stored in R2.
        """
        return self.r2_uploader.s3_client.generate_presigned_url(
            ClientMethod="get_object",
            Params={"Bucket": self.r2_uploader.bucket_name, "Key": r2_lora_key},
            ExpiresIn=expires_in
        )

    async def _resolve_image_bytes(self, image_source: str) -> bytes:
        """
        Resolves raw image bytes from either inline data URIs (Base64) 
        or remote HTTP/HTTPS URLs without touching local storage.
        """
        if image_source.startswith("data:image"):
            _, encoded_data = image_source.split(",", 1)
            return base64.b64decode(encoded_data)

        def fetch():
            res = self.http_session.get(image_source, timeout=self.timeout)
            res.raise_for_status()
            return res.content

        return await asyncio.to_thread(fetch)

    async def _stream_bytes_to_r2(self, image_bytes: bytes, target_key: str) -> str:
        """Uploads in-memory bytes directly to Cloudflare R2 and returns canonical URL."""
        def upload():
            self.r2_uploader.s3_client.upload_fileobj(
                io.BytesIO(image_bytes),
                self.r2_uploader.bucket_name,
                target_key,
                ExtraArgs={"ContentType": "image/png"}
            )

        await asyncio.to_thread(upload)
        r2_domain = self.r2_uploader.get_r2_domain().rstrip("/")
        return f"{r2_domain}/{target_key}"

    # =========================================================================
    # High-Performance Generation Methods
    # =========================================================================

    async def generate_flux_lora_keyframe(
        self,
        job_id: int,
        prompt: str,
        r2_lora_key: str,
        filename_slug: str,
        r2_folder: str,
        conn: psycopg.AsyncConnection,
        image_size: str = "landscape_16_9",
        num_inference_steps: int = 28,
        guidance_scale: float = 3.5,
        lora_scale: float = 1.0
    ) -> Optional[str]:
        """
        [Certain] Generates a FLUX image with dynamic R2 LoRA injection via Fal.ai.
        Streams bytes directly to R2 and transitions PostgreSQL state machine from 'processing' to 'image_ready'.
        """
        print(f"\n🚀 [JOB {job_id}] Initializing Fal.ai FLUX LoRA for '{filename_slug}'...")

        try:
            # 1. Atomic state update: Processing
            async with conn.cursor() as cursor:
                await cursor.execute("""
                    UPDATE claro3l.keyframes 
                    SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'processing') 
                    WHERE id = %s;
                """, (job_id,))
                await conn.commit()

            # 2. Resolve presigned LoRA URL
            secure_lora_url = self.get_presigned_lora_url(r2_lora_key)

            # 3. Execute Fal inference
            output = await asyncio.to_thread(
                fal_client.subscribe,
                self.DEFAULT_FLUX_LORA_ENDPOINT,
                arguments={
                    "prompt": prompt,
                    "loras": [{"path": secure_lora_url, "scale": lora_scale}],
                    "image_size": image_size,
                    "num_inference_steps": num_inference_steps,
                    "guidance_scale": guidance_scale,
                    "sync_mode": True
                }
            )

            images = output.get("images", [])
            if not images or "url" not in images[0]:
                raise ValueError(f"Invalid payload returned from Fal.ai: {output}")

            raw_image_url = images[0]["url"]

            # 4. In-memory transfer to R2
            image_bytes = await self._resolve_image_bytes(raw_image_url)
            target_key = f"{r2_folder.strip('/')}/{filename_slug}.png"
            final_r2_url = await self._stream_bytes_to_r2(image_bytes, target_key)

            # 5. Atomic state update: Image Ready
            async with conn.cursor() as cursor:
                await cursor.execute("""
                    UPDATE claro3l.keyframes 
                    SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'image_ready'), 
                        r2_fal_flux_keyframe_image_url = %s 
                    WHERE id = %s;
                """, (final_r2_url, job_id))
                await conn.commit()

            print(f"🎉 [JOB {job_id}] Completed and archived: {final_r2_url}")
            return final_r2_url

        except Exception as e:
            print(f"❌ [JOB {job_id}] Execution Failed: {e}")
            async with conn.cursor() as cursor:
                await cursor.execute("""
                    UPDATE claro3l.keyframes 
                    SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'failed') 
                    WHERE id = %s;
                """, (job_id,))
                await conn.commit()
            return None

    async def generate_flux_controlnet_keyframe(
        self,
        job_id: int,
        generic_pose_prompt: str,
        final_prompt: str,
        r2_lora_key: str,
        filename_slug: str,
        r2_folder: str,
        conn: psycopg.AsyncConnection,
        control_type: str = "depth",
        control_strength: float = 0.85,
        lora_scale: float = 0.95
    ) -> Optional[str]:
        """
        [Certain] Executes two-step ControlNet generation:
        1. Fast Schnell structural dummy pose -> R2 'poses/'
        2. Depth ControlNet + LoRA keyframe -> R2 '{r2_folder}/'
        """
        print(f"\n🦴 [JOB {job_id}] Generating structural dummy pose via FLUX Schnell...")

        try:
            # 1. State update: Processing
            async with conn.cursor() as cursor:
                await cursor.execute("""
                    UPDATE claro3l.keyframes 
                    SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'processing') 
                    WHERE id = %s;
                """, (job_id,))
                await conn.commit()

            # 2. Step 1: Schnell Dummy Pose (omitting sync_mode to obtain hosted URL)
            dummy_res = await asyncio.to_thread(
                fal_client.run,
                self.DEFAULT_FLUX_SCHNELL_ENDPOINT,
                arguments={
                    "prompt": generic_pose_prompt,
                    "image_size": "landscape_16_9",
                    "num_inference_steps": 4
                }
            )

            dummy_images = dummy_res.get("images", [])
            if not dummy_images or "url" not in dummy_images[0]:
                raise ValueError(f"Failed to generate pose reference: {dummy_res}")

            dummy_source_url = dummy_images[0]["url"]
            dummy_bytes = await self._resolve_image_bytes(dummy_source_url)
            pose_key = f"poses/{filename_slug}.png"
            final_r2_pose_url = await self._stream_bytes_to_r2(dummy_bytes, pose_key)
            print(f"🔗 [JOB {job_id}] Structural pose secured in R2: {final_r2_pose_url}")

            # 3. Step 2: ControlNet + LoRA Render
            print(f"🎨 [JOB {job_id}] Firing ControlNet + LoRA render...")
            secure_lora_url = self.get_presigned_lora_url(r2_lora_key)

            final_output = await asyncio.to_thread(
                fal_client.run,
                self.DEFAULT_FLUX_CONTROLNET_ENDPOINT,
                arguments={
                    "prompt": final_prompt,
                    "control_image_url": final_r2_pose_url,
                    "control_type": control_type,
                    "control_strength": control_strength,
                    "loras": [{"path": secure_lora_url, "scale": lora_scale}],
                    "image_size": {
                        "width": 1280,
                        "height": 720
                    },
                    "sync_mode": True
                }
            )

            images = final_output.get("images", [])
            if not images or "url" not in images[0]:
                raise ValueError(f"Invalid response from Fal.ai ControlNet: {final_output}")

            keyframe_bytes = await self._resolve_image_bytes(images[0]["url"])
            keyframe_key = f"{r2_folder.strip('/')}/{filename_slug}.png"
            final_r2_keyframe_url = await self._stream_bytes_to_r2(keyframe_bytes, keyframe_key)

            # 4. Atomic state update: Image Ready
            async with conn.cursor() as cursor:
                await cursor.execute("""
                    UPDATE claro3l.keyframes 
                    SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'image_ready'), 
                        r2_fal_flux_generic_image_url = %s,
                        r2_fal_flux_keyframe_image_url = %s 
                    WHERE id = %s;
                """, (final_r2_pose_url, final_r2_keyframe_url, job_id))
                await conn.commit()

            print(f"✅ [JOB {job_id}] Keyframe state updated to 'image_ready'.")
            return final_r2_keyframe_url

        except Exception as e:
            print(f"❌ [JOB {job_id}] Pipeline Failed: {e}")
            async with conn.cursor() as cursor:
                await cursor.execute("""
                    UPDATE claro3l.keyframes 
                    SET status_id = (SELECT id FROM claro3l.job_statuses WHERE status_name = 'failed') 
                    WHERE id = %s;
                """, (job_id,))
                await conn.commit()
            return None

    def close(self) -> None:
        """Closes internal HTTP session pool."""
        self.http_session.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.close()