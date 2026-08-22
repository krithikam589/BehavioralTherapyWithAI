import os
import io
import asyncio
import aiohttp
import fal_client
from typing import Optional, Tuple
from dotenv import load_dotenv

# Assumes your existing Cloudflare R2 implementation
from storage.r2_uploader import R2Uploader

load_dotenv()


class FalFluxPipelineClient:
    """
    [Certain] Multi-stage FLUX.1 [dev] pipeline orchestrator via Fal.ai.
    Optimized for zero-latency CDN chaining and asynchronous R2 persistence.
    """

    # Official Fal endpoints for FLUX.1
    FLUX_DEV_ENDPOINT = "fal-ai/flux/dev"
    FLUX_I2I_ENDPOINT = "fal-ai/flux/dev/image-to-image"

    def __init__(self, r2_uploader: Optional[R2Uploader] = None):
        if not os.getenv("FAL_KEY"):
            raise ValueError("❌ Missing FAL_KEY. Set it in your .env file.")

        self.r2_uploader = r2_uploader or R2Uploader()

    async def _async_upload_to_r2(self, fal_url: str, target_key: str) -> str:
        """Pulls the generated image from Fal's CDN and streams it directly to R2."""
        async with aiohttp.ClientSession() as session:
            async with session.get(fal_url) as response:
                response.raise_for_status()
                image_bytes = await response.read()

        def upload():
            buffer = io.BytesIO(image_bytes)
            self.r2_uploader.s3_client.upload_fileobj(
                buffer,
                self.r2_uploader.bucket_name,
                target_key,
                ExtraArgs={"ContentType": "image/png"}
            )

        await asyncio.to_thread(upload)
        r2_domain = self.r2_uploader.get_r2_domain().rstrip('/')
        return f"{r2_domain}/{target_key}"

    async def generate_keyframe_sequence(
            self,
            lora_url: str,
            prompt_a: str,
            prompt_b: str,
            slug: str,
            lora_scale: float = 0.85,
            i2i_strength: float = 0.65
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Executes the dual-guidance sequence natively on Fal GPU clusters.
        """
        print(f"🚀 [FRAME A] Dispatching Base Generation for {slug}...")

        # 1. Generate Frame A (Text-to-Image + LoRA)
        args_a = {
            "prompt": prompt_a,
            "image_size": "square_hd",
            "num_inference_steps": 28,
            "guidance_scale": 3.5,
            "enable_safety_checker": False,
            "output_format": "png",
            "loras": [
                {
                    "path": lora_url,
                    "scale": lora_scale
                }
            ]
        }

        try:
            # Using asyncio.to_thread because fal_client.subscribe is synchronous under the hood in some SDK versions
            result_a = await asyncio.to_thread(
                fal_client.subscribe,
                self.FLUX_DEV_ENDPOINT,
                arguments=args_a
            )
            fal_url_a = result_a["images"][0]["url"]
            print(f"   ✅ Frame A generated on CDN: {fal_url_a}")

        except Exception as e:
            print(f"   ❌ Frame A Failed: {e}")
            return None, None

        print(f"🚀 [FRAME B] Dispatching Image-to-Image Action Shift...")

        # 2. Generate Frame B (Image-to-Image + Frame A URL + LoRA)
        args_b = {
            "prompt": prompt_b,
            "image_url": fal_url_a,  # [Certain] Directly chain the CDN URL. Do not download.
            "strength": i2i_strength,  # Controls how much of Frame A's structure is retained
            "image_size": "square_hd",
            "num_inference_steps": 28,
            "guidance_scale": 3.5,
            "enable_safety_checker": False,
            "output_format": "png",
            "loras": [
                {
                    "path": lora_url,
                    "scale": lora_scale
                }
            ]
        }

        try:
            result_b = await asyncio.to_thread(
                fal_client.subscribe,
                self.FLUX_I2I_ENDPOINT,
                arguments=args_b
            )
            fal_url_b = result_b["images"][0]["url"]
            print(f"   ✅ Frame B generated on CDN: {fal_url_b}")

        except Exception as e:
            print(f"   ❌ Frame B Failed: {e}")
            return fal_url_a, None

        # 3. Parallel Async Persistence to R2
        print(f"☁️ Persisting both frames to Cloudflare R2...")
        task_a = self._async_upload_to_r2(fal_url_a, f"keyframes/{slug}_a.png")
        task_b = self._async_upload_to_r2(fal_url_b, f"keyframes/{slug}_b.png")

        r2_url_a, r2_url_b = await asyncio.gather(task_a, task_b)

        print(f"🎉 Sequence Complete.")
        return r2_url_a, r2_url_b


# =========================================================================
# Execution Example
# =========================================================================
async def main():
    # Replace with your actual R2 LoRA URL
    chrm1l0_lora: str = "https://your-r2-domain.com/loras/chrm1L0.safetensors"

    prompt_a = (
        "2D flat vector illustration of chrm1L0, an 8 year old boy with dark short messy hair. "
        "He is wearing light-blue long-sleeve pajamas with dark-blue collar trim and bare feet. "
        "Side profile view, leaning forward at a sharp 90-degree waist bend over a white bathroom sink basin. "
        "Both hands are gripping the sink outer rim. He is spitting a thin vertical stream of clean water into the sink drain. "
        "Blue-tiled wall background. Sharp bold line art, solid flat color fills, high contrast, minimalist geometric illustration."
    )

    prompt_b = (
        "2D flat vector illustration of chrm1L0, sequential next frame in the exact same bathroom scene. "
        "He is standing upright at the white bathroom sink, wearing the identical light-blue pajamas with dark-blue collar trim. "
        "He is holding a plastic cup away from him, looking surprised with wide eyes as water spills down his chin onto his shirt front. "
        "Exact same camera angle, exact same blue-tiled wall background. Sharp bold line art, solid flat color fills."
    )

    pipeline = FalFluxPipelineClient()
    r2_a, r2_b = await pipeline.generate_keyframe_sequence(
        lora_url=chrm1l0_lora,
        prompt_a=prompt_a,
        prompt_b=prompt_b,
        slug="scene_01_water_rinse"
    )

    print(f"Final A: {r2_a}")
    print(f"Final B: {r2_b}")


if __name__ == "__main__":
    asyncio.run(main())