#!/usr/bin/env python3
"""
VLM Extraction Benchmark Script

Extracts data from epidemic curve images using multiple vision-language models.
"""

import argparse
import base64
import json
import os
import re
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import wraps
from pathlib import Path
from dataclasses import dataclass

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# Model configurations
MODELS = {
    "gpt": {
        "provider": "openai",
        "model": "gpt-5.2",
    },
    "claude": {
        "provider": "anthropic",
        "model": "claude-opus-4-5-20251101",
    },
    "gemini": {
        "provider": "google",
        "model": "gemini-2.5-pro",
    },
    "qwen": {
        "provider": "openrouter",
        "model": "qwen/qwen3-vl-235b-a22b-instruct",
    },
}

EXTRACTION_PROMPT = """Here is an image of a chart.
Please extract the numerical data it represents and return it in TSV (tab-separated values) format with appropriate headers.
For time-series charts, extract datapoints for **all timepoints without any gaps**, even if a timepoint is **not explicitly shown on the x axis**.
For series column headers, **use the y axis label if there is a single series in the image, and the series label (e.g., from the legend) if there is more than one series**.
When a value is missing, **use "nan"**.
Copy the headers exactly as they are in the image where applicable.
IMPORTANT: For the TSV, use a tab character (\\t) as the separator.
Remember: The sole output should be the TSV table surrounded by ```tsv``` and nothing else."""


def retry_with_backoff(max_retries=3, base_delay=10, max_delay=60):
    """Retry decorator with exponential backoff for transient API errors."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    error_str = str(e).lower()
                    # Check if error is retryable
                    retryable = any(x in error_str for x in [
                        "timeout", "503", "502", "504", "429",
                        "unavailable", "cancelled", "overloaded",
                        "rate limit", "connection"
                    ])
                    if not retryable or attempt == max_retries - 1:
                        raise
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    time.sleep(delay)
            raise last_exception
        return wrapper
    return decorator


@dataclass
class ExtractionResult:
    tsv_content: str
    input_tokens: int
    output_tokens: int


def encode_image(image_path: Path) -> tuple[str, str]:
    """Encode image to base64 and determine media type."""
    suffix = image_path.suffix.lower()
    media_type = "image/png" if suffix == ".png" else "image/jpeg"

    with open(image_path, "rb") as f:
        image_data = base64.standard_b64encode(f.read()).decode("utf-8")

    return image_data, media_type


def parse_tsv_from_response(response: str) -> str:
    """Extract TSV content from markdown code block."""
    # Try to find ```tsv ... ``` block
    match = re.search(r"```tsv\s*\n(.*?)```", response, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Fallback: try generic code block
    match = re.search(r"```\s*\n(.*?)```", response, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Last resort: return the whole response stripped
    return response.strip()


@retry_with_backoff(max_retries=3)
def extract_with_openai(image_path: Path, model: str) -> ExtractionResult:
    """Extract data using OpenAI API."""
    from openai import OpenAI

    client = OpenAI()
    image_data, media_type = encode_image(image_path)

    response = client.chat.completions.create(
        model=model,
        timeout=300,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{image_data}"
                        },
                    },
                    {
                        "type": "text",
                        "text": EXTRACTION_PROMPT,
                    },
                ],
            }
        ],
    )

    tsv_content = parse_tsv_from_response(response.choices[0].message.content)

    return ExtractionResult(
        tsv_content=tsv_content,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
    )


@retry_with_backoff(max_retries=3)
def extract_with_anthropic(image_path: Path, model: str) -> ExtractionResult:
    """Extract data using Anthropic API."""
    import anthropic

    client = anthropic.Anthropic()
    image_data, media_type = encode_image(image_path)

    response = client.messages.create(
        model=model,
        max_tokens=16000,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_data,
                        },
                    },
                    {
                        "type": "text",
                        "text": EXTRACTION_PROMPT,
                    },
                ],
            }
        ],
    )

    tsv_content = parse_tsv_from_response(response.content[0].text)

    return ExtractionResult(
        tsv_content=tsv_content,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )


@retry_with_backoff(max_retries=3)
def extract_with_google(image_path: Path, model: str) -> ExtractionResult:
    """Extract data using Google GenAI API."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

    # Read image and encode as base64
    image_data, media_type = encode_image(image_path)

    response = client.models.generate_content(
        model=model,
        contents=[
            types.Content(
                parts=[
                    types.Part.from_bytes(data=base64.b64decode(image_data), mime_type=media_type),
                    types.Part.from_text(text=EXTRACTION_PROMPT),
                ]
            )
        ],
    )

    tsv_content = parse_tsv_from_response(response.text)

    # Google API token counting
    input_tokens = response.usage_metadata.prompt_token_count
    output_tokens = response.usage_metadata.candidates_token_count

    return ExtractionResult(
        tsv_content=tsv_content,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


@retry_with_backoff(max_retries=3)
def extract_with_openrouter(image_path: Path, model: str) -> ExtractionResult:
    """Extract data using OpenRouter API."""
    from openai import OpenAI

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY"),
    )

    image_data, media_type = encode_image(image_path)

    response = client.chat.completions.create(
        model=model,
        timeout=300,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{image_data}"
                        },
                    },
                    {
                        "type": "text",
                        "text": EXTRACTION_PROMPT,
                    },
                ],
            }
        ],
    )

    tsv_content = parse_tsv_from_response(response.choices[0].message.content)

    return ExtractionResult(
        tsv_content=tsv_content,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
    )


def extract_data(image_path: Path, model_name: str) -> ExtractionResult:
    """Extract data from image using specified model."""
    config = MODELS[model_name]
    provider = config["provider"]
    model = config["model"]

    if provider == "openai":
        return extract_with_openai(image_path, model)
    elif provider == "anthropic":
        return extract_with_anthropic(image_path, model)
    elif provider == "google":
        return extract_with_google(image_path, model)
    elif provider == "openrouter":
        return extract_with_openrouter(image_path, model)
    else:
        raise ValueError(f"Unknown provider: {provider}")


def load_token_usage(output_dir: Path) -> dict:
    """Load existing token usage data."""
    usage_file = output_dir / "token_usage.json"
    if usage_file.exists():
        with open(usage_file) as f:
            return json.load(f)
    return {}


def save_token_usage(output_dir: Path, usage: dict, lock: threading.Lock = None):
    """Save token usage data (thread-safe if lock provided)."""
    usage_file = output_dir / "token_usage.json"
    if lock:
        with lock:
            with open(usage_file, "w") as f:
                json.dump(usage, f, indent=2)
    else:
        with open(usage_file, "w") as f:
            json.dump(usage, f, indent=2)


def get_image_files(dataset_path: Path) -> list[Path]:
    """Get list of image files from dataset directory."""
    extensions = {".png", ".jpg", ".jpeg"}
    files = [f for f in dataset_path.iterdir() if f.suffix.lower() in extensions]
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description="Extract data from chart images using VLMs")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/EpiCurveBench/images"),
        help="Path to dataset images directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Output directory for extracted TSVs",
    )
    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()),
        nargs="+",
        help="Model(s) to use (default: all models)",
    )
    parser.add_argument(
        "--subset",
        type=int,
        help="Number of images to process (random subset)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all images (overrides --subset)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for subset selection",
    )
    parser.add_argument(
        "--ids",
        type=str,
        help="Specific image IDs to process (e.g., '566-634' or '1,2,3')",
    )

    args = parser.parse_args()

    # Derive dataset name from path (use parent of images folder)
    # e.g., data/EpiCurveBench/images -> EpiCurveBench
    dataset_name = args.dataset.parent.name if args.dataset.name == "images" else args.dataset.name

    # Setup output directory with dataset subdirectory
    output_dir = args.output / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    models = args.model if args.model else list(MODELS.keys())

    print(f"Dataset: {dataset_name}")

    # Get image files
    image_files = get_image_files(args.dataset)
    print(f"Found {len(image_files)} images in {args.dataset}")

    # Filter by specific IDs if specified
    if args.ids:
        if '-' in args.ids and ',' not in args.ids:
            # Range format: "566-634"
            start, end = map(int, args.ids.split('-'))
            target_ids = set(str(i) for i in range(start, end + 1))
        else:
            # Comma-separated format: "1,2,3"
            target_ids = set(args.ids.split(','))
        image_files = [f for f in image_files if f.stem in target_ids]
        print(f"Filtered to {len(image_files)} images matching IDs: {args.ids}")
    # Select subset if specified
    elif not args.all and args.subset:
        random.seed(args.seed)
        image_files = random.sample(image_files, min(args.subset, len(image_files)))
        print(f"Selected {len(image_files)} images (seed={args.seed})")

    # Load existing token usage
    token_usage = load_token_usage(output_dir)
    token_lock = threading.Lock()

    def process_model(model_name: str, pbar_position: int):
        """Process all images for a single model."""
        for image_path in tqdm(image_files, desc=model_name, position=pbar_position, leave=True):
            output_name = f"{model_name}_{image_path.stem}.tsv"
            output_path = output_dir / output_name

            # Skip if already processed
            if output_path.exists():
                continue

            try:
                result = extract_data(image_path, model_name)

                # Save TSV
                with open(output_path, "w") as f:
                    f.write(result.tsv_content)

                # Update token usage (thread-safe)
                usage_key = f"{model_name}_{image_path.stem}"
                with token_lock:
                    token_usage[usage_key] = {
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                    }
                save_token_usage(output_dir, token_usage, token_lock)

                # Add delay for GPT to avoid rate limiting
                if model_name == "gpt":
                    time.sleep(2)

            except Exception as e:
                tqdm.write(f"Error processing {image_path.name} with {model_name}: {e}")
                continue

    # Process models in parallel
    print(f"\nProcessing {len(models)} models in parallel...")
    with ThreadPoolExecutor(max_workers=len(models)) as executor:
        futures = {
            executor.submit(process_model, model_name, i): model_name
            for i, model_name in enumerate(models)
        }
        for future in as_completed(futures):
            model_name = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"Model {model_name} failed: {e}")

    print(f"\nDone! Results saved to {output_dir}/")


if __name__ == "__main__":
    main()
