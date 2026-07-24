import os
import asyncio
import requests
import replicate
from pathlib import Path
from storage.r2_uploader import R2Uploader


async def generate_and_upload_video_keyframe(
        prompt: str,
        negative_prompt: str,
        first_frame_image_url: str,
        filename: str,
        r2_folder: str,
        engine: str = "minimax"
):
    """
    Executes an Image-to-Video generation using an asynchronous polling loop.
    Supports Minimax (Hailuo) and HunyuanVideo architectures.
    """
    r2_uploader = R2Uploader()
    print(f"🚀 Firing Replicate API call for I2V ({engine})...")

    # 1. Map Model and Engine-Specific Payloads
    if engine.lower() == "minimax":
        model_version = "minimax/video-01"
        payload = {
            "prompt": prompt,
            "first_frame_image": first_frame_image_url,
            # Force Minimax to respect your exact 2D negative prompts instead of auto-optimizing
            "prompt_optimizer": False
        }
    elif engine.lower() == "hunyuan":
        # Note: Depending on the specific Replicate wrapper (e.g., tencent or kijai),
        # the parameter might be 'image' instead of 'first_frame_image'.
        model_version = "tencent/hunyuan-video"
        payload = {
            "prompt": prompt,
            "image": first_frame_image_url,
            "negative_prompt": negative_prompt
        }
    else:
        print(f"❌ [FAILED] Unsupported video engine: {engine}")
        return None

    try:
        # 2. CREATE the prediction asynchronously (Do NOT use replicate.run)
        # This returns immediately with a tracking ID instead of blocking for 5 minutes.
        prediction = await asyncio.to_thread(
            replicate.predictions.create,
            version=model_version,
            input=payload
        )

        print(f"⏳ [POLLING] Replicate job {prediction.id} started. Waiting for rendering to complete...")

        # 3. Asynchronous Polling Loop
        # Gives the event loop breathing room while checking status every 10 seconds.
        while prediction.status not in ["succeeded", "failed", "canceled"]:
            await asyncio.sleep(10)
            await asyncio.to_thread(prediction.reload)
            print(f"   [{prediction.status.upper()}] - Rendering {filename}...")

        if prediction.status != "succeeded":
            print(f"❌ [FAILED] Video generation halted. Status: {prediction.status}")
            if prediction.error:
                print(f"   Error Details: {prediction.error}")
            return None

        # 4. Defensively Parse the Output (Video wrappers usually return raw strings or file objects)
        video_url = None
        output = prediction.output

        if isinstance(output, list) and len(output) > 0:
            first_item = output[0]
            if hasattr(first_item, 'url'):
                video_url = first_item.url
            elif isinstance(first_item, str):
                video_url = first_item
        elif isinstance(output, str):
            video_url = output
        elif hasattr(output, 'url'):
            video_url = output.url

        if not video_url:
            print(f"❌ [FAILED] Unrecognized output schema for {filename}: {output}")
            return None

        print(f"📥 [DOWNLOAD] Fetching {filename}.mp4 from {video_url}...")

        # 5. Asynchronously download the MP4
        response = await asyncio.to_thread(requests.get, str(video_url), stream=True)
        response.raise_for_status()

        output_dir = Path("temp_video_frames")
        output_dir.mkdir(exist_ok=True)
        local_filepath = output_dir / f"{filename}.mp4"

        # Stream chunks to avoid RAM overflow on large video files
        with open(local_filepath, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        print(f"☁️ [UPLOAD] Pushing {filename}.mp4 to R2...")

        # 6. Upload MP4 to R2 storage
        await asyncio.to_thread(
            r2_uploader.upload_image,  # Note: Depending on your r2_uploader, ensure it supports .mp4 mimetypes
            local_file_path=str(local_filepath),
            category=r2_folder
        )

        if local_filepath.exists():
            os.remove(local_filepath)

        print(f"✅ [SUCCESS] {filename}.mp4 ready and cleaned up!")
        return True

    except Exception as e:
        print(f"❌ [ERROR] Failed to process {filename}: {e}")
        return None