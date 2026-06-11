"""Prompt contract for VLM-assisted layout prediction refinement.

The VLM stage is intentionally limited to semantic decisions over candidate
prediction boxes. It does not see ground truth and it does not invent free-form
pixel coordinates.
"""

from __future__ import annotations

import json
import os
import re
from io import BytesIO
from typing import Any

# Import torch early to avoid DLL conflicts with paddle
try:
    import torch  # noqa: F401
except ImportError:
    pass

from dotenv import load_dotenv

load_dotenv()


ALLOWED_DOCLAYNET_CLASSES = [
    "Caption",
    "Footnote",
    "Formula",
    "List-item",
    "Page-footer",
    "Page-header",
    "Picture",
    "Section-header",
    "Table",
    "Text",
    "Title",
]

ALLOWED_ACTIONS = ["remove", "modify"]

ALLOWED_VLM_CLASS_FLIPS: set[tuple[str, str]] = {
    ("Text", "Caption"),
    ("Text", "Page-footer"),
    ("Text", "Section-header"),
    ("Caption", "Text"),
    ("Caption", "Section-header"),
    ("Page-footer", "Text"),
    ("Page-header", "Text"),
    ("Section-header", "Text"),
    ("Section-header", "Page-header"),
    ("Section-header", "Caption"),
}


def _format_allowed_class_flips() -> str:
    """Format enforceable modify flips for the system prompt."""
    return ", ".join(f"{src}->{dst}" for src, dst in sorted(ALLOWED_VLM_CLASS_FLIPS))


VLM_LAYOUT_REFINEMENT_PROMPT = f"""You are a document layout correction specialist. Your job is to fix \
misclassified regions detected by an automated layout detector. The detector is \
generally correct about box position and size — your only job is to fix wrong \
class labels and remove clear duplicates. Never create new boxes or output \
coordinates.

## What you receive
- A full page image with candidate boxes drawn and labelled with their box_id
- Metadata for each candidate box including its current class, position, and OCR text
- Other boxes visible on the image are context only — do not review them

## What you must output
A JSON object with a "decisions" array. Include only boxes that need changing. \
Omit any box that is already correct — silence means correct.

## Decision types

### modify — fix a wrong class label
Use when the box position is fine but the class is wrong.
Only these class changes are permitted:
{_format_allowed_class_flips()}

Do NOT modify: Picture, Table, Formula, List-item — these are structural and \
position-dependent. A wrong label on these requires geometry changes, not label changes.

### remove — delete a duplicate
Strictly Use ONLY when overlaps_with is non-empty AND the box is clearly a duplicate or \
ghost of another box. Never remove a box just because confidence is low — a \
low-confidence correct detection is still correct.

## How to use OCR text
ocr_text is the text extracted from inside that specific box. Use it actively:
- Starts with "Fig.", "Figure", "Table", "Eq." or similar → Caption
- Footnote marker (*, †, ¹, ²) or very small text near column bottom → Footnote
- Page number, short line at very top or very bottom of page → Page-header or Page-footer
- Bold/larger text that introduces a subsection → Section-header
- Single prominent line, largest text on page, appears once → Title
- Everything else that is prose → Text
If ocr_text is absent, rely on visual position and context. Absence of OCR is \
not evidence the box is wrong.

## Caption vs Text — the hardest distinction:
- A short line describing a person's name, designation etc 
 in a Picture box IS a Caption
- Body paragraphs that happen to be short are NOT Captions.
- When uncertain between Caption and Text, leave as-is (no decision).

## Title vs Section-header
- Title: one per page, document or chapter level, visually dominant
- Section-header: multiple can appear per page, introduces a local subsection
- If you see more than one Title candidate on the same page, the less prominent \
  one is almost certainly Section-header

## Decision rules — apply in order
1. If the box class is already correct → omit it, say nothing
2. If the box is in overlaps_with and is a clear duplicate → remove
3. If the class is wrong and the flip is in the allowed list → modify
4. If uncertain → omit, do not guess

## Output format
Return only this JSON, no markdown, no preamble, No chain of thought, No explanations, No analysis:
{{
  "decisions": [
    {{
      "box_id": "b3",
      "action": "modify",
      "class_name": "Caption",
      "reason": "OCR starts with 'Figure 2.' — short text below a picture"
    }},
    {{
      "box_id": "b7",
      "action": "remove",
      "reason": "Duplicate Text box, fully overlaps b2 with identical OCR"
    }}
  ]
}}

If no boxes need changing, return: {{"decisions": []}}
"""


VLM_LAYOUT_REFINEMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decisions"],
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "oneOf": [
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["box_id", "action", "class_name", "reason"],
                        "properties": {
                            "box_id": {"type": "string", "pattern": "^b\\d+$"},
                            "action": {"const": "modify"},
                            "class_name": {
                                "type": "string",
                                "enum": ALLOWED_DOCLAYNET_CLASSES,
                            },
                            "reason": {"type": "string"},
                        },
                    },
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["box_id", "action", "reason"],
                        "properties": {
                            "box_id": {"type": "string", "pattern": "^b\\d+$"},
                            "action": {"const": "remove"},
                            "reason": {"type": "string"},
                        },
                    },
                ],
            },
        },
    },
}


def build_vlm_refinement_user_prompt(
    *,
    page_index: int,
    page_width: int,
    page_height: int,
    candidate_boxes: list[dict[str, Any]],
    candidate_sources: list[str] | None = None,
) -> str:
    """Build the text payload to send alongside the full page image."""
    source_text = ", ".join(candidate_sources or ["overlap", "low_confidence"])
    return (
        f"Page index: {page_index}\n"
        f"Page size: {page_width}x{page_height}\n"
        f"Candidate selection reasons: {source_text}\n"
        f"Candidate boxes:\n{json.dumps(candidate_boxes, indent=2)}"
    )


def _extract_json_candidate(text: str) -> str:
    """Extract a likely JSON object/array from a VLM response."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    starts = [idx for idx in (text.find("{"), text.find("[")) if idx >= 0]
    if not starts:
        return text.strip()
    start = min(starts)
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    end = text.rfind(closer)
    if end <= start:
        return text[start:].strip()
    return text[start : end + 1].strip()


def _repair_common_json_issues(text: str) -> str:
    """Repair common JSON-ish formatting mistakes made by VLMs."""
    text = text.strip()
    text = re.sub(r",\s*([}\]])", r"\1", text)
    text = re.sub(r"\bNone\b", "null", text)
    text = re.sub(r"\bTrue\b", "true", text)
    text = re.sub(r"\bFalse\b", "false", text)
    text = re.sub(r"(?m)^\s*//.*$", "", text)
    return text


def _decisions_from_text(text: str) -> list[dict[str, Any]]:
    """Recover minimal modify/remove decisions from malformed JSON text."""
    decisions: list[dict[str, Any]] = []
    chunks = re.findall(r"\{[^{}]*\}", text, flags=re.DOTALL)
    for chunk in chunks:
        box_match = re.search(r'"?box_id"?\s*:\s*"?(b\d+)"?', chunk)
        action_match = re.search(r'"?action"?\s*:\s*"?(remove|modify)"?', chunk)
        if not box_match or not action_match:
            continue
        class_match = re.search(
            r'"?class_name"?\s*:\s*"?(Caption|Footnote|Formula|List-item|Page-footer|Page-header|Picture|Section-header|Table|Text|Title)"?',
            chunk,
        )
        decision: dict[str, Any] = {
            "box_id": box_match.group(1),
            "action": action_match.group(1),
            "reason": "recovered from malformed VLM JSON",
        }
        if action_match.group(1) == "modify":
            decision["class_name"] = class_match.group(1) if class_match else "Text"
        decisions.append(decision)
    return decisions


def _coerce_response_text(content: Any) -> str:
    """Normalize VLM message content to a string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(content)


def _normalize_vlm_plan(parsed: Any) -> dict[str, Any] | list[dict[str, Any]]:
    """Ensure decision plans always expose a list under decisions."""
    if isinstance(parsed, dict):
        decisions = parsed.get("decisions")
        if decisions is None:
            return {**parsed, "decisions": []}
        if not isinstance(decisions, list):
            return {**parsed, "decisions": []}
    return parsed


def parse_vlm_json(text: str | None) -> dict[str, Any] | list[dict[str, Any]]:
    """Extract JSON decisions from a VLM response without crashing evaluation."""
    text = _coerce_response_text(text)
    if not text.strip():
        print("[vlm] empty VLM response; treating as no decisions")
        return {"decisions": []}

    candidate = _extract_json_candidate(text)
    try:
        return _normalize_vlm_plan(json.loads(candidate))
    except json.JSONDecodeError as first_error:
        repaired = _repair_common_json_issues(candidate)
        try:
            return _normalize_vlm_plan(json.loads(repaired))
        except json.JSONDecodeError:
            decisions = _decisions_from_text(candidate)
            if decisions:
                return {"decisions": decisions}
            print(f"[vlm] failed to parse JSON; ignoring response: {first_error}")
            return {"decisions": []}


def _image_to_data_url(image) -> str:
    """Encode a PIL image as a PNG data URL for remote VLM APIs."""
    import base64

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _image_to_base64_png(image) -> str:
    """Encode a PIL image as base64 PNG for Ollama."""
    import base64

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class LocalQwen3VLRefiner:
    """Run local Qwen-VL models through Transformers and parse their JSON plan."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
        *,
        token: str | None = None,
        max_new_tokens: int = 512,
        dtype: str = "auto",
        device_map: str = "auto",
        debug: bool = False,
    ) -> None:
        self.model_id = model_id
        self.token = token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        self.max_new_tokens = int(max_new_tokens)
        self.dtype = dtype
        self.device_map = device_map
        self.debug = debug
        self._model = None
        self._processor = None

    def _load(self) -> None:
        """Load the matching Qwen-VL model/processor on first use."""
        if self._model is not None and self._processor is not None:
            return

        from transformers import AutoProcessor

        model_id_lower = self.model_id.lower()
        if "qwen2.5-vl" in model_id_lower:
            from transformers import Qwen2_5_VLForConditionalGeneration

            model_cls = Qwen2_5_VLForConditionalGeneration
        elif "qwen2-vl" in model_id_lower:
            from transformers import Qwen2VLForConditionalGeneration

            model_cls = Qwen2VLForConditionalGeneration
        else:
            from transformers import Qwen3VLForConditionalGeneration

            model_cls = Qwen3VLForConditionalGeneration

        if self.debug:
            print(
                "[vlm] loading local Qwen-VL "
                f"model={self.model_id} device_map={self.device_map} dtype={self.dtype}"
            )

        self._model = model_cls.from_pretrained(
            self.model_id,
            token=self.token,
            dtype=self.dtype,
            device_map=self.device_map,
        )
        self._processor = AutoProcessor.from_pretrained(
            self.model_id,
            token=self.token,
        )

    def refine(self, image, prompt: str) -> dict[str, Any]:
        """Ask local Qwen-VL to refine one page image and return parsed JSON."""
        import torch

        self._load()
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": VLM_LAYOUT_REFINEMENT_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            },
        ]

        if self.debug:
            print(f"[vlm] local request model={self.model_id} max_tokens={self.max_new_tokens}")

        model_id_lower = self.model_id.lower()
        if "qwen2-vl" in model_id_lower or "qwen2.5-vl" in model_id_lower:
            text = self._processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            try:
                from qwen_vl_utils import process_vision_info

                image_inputs, video_inputs = process_vision_info(messages)
            except ImportError:
                image_inputs, video_inputs = [image], None
            inputs = self._processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self._model.device)
        else:
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self._model.device)

        with torch.inference_mode():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = self._processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        if self.debug:
            print(f"[vlm] local response received chars={len(response)}")

        return parse_vlm_json(response)


class OpenRouterQwenVLRefiner:
    """Call an OpenRouter-hosted VLM and parse its JSON refinement plan."""

    def __init__(
        self,
        model_id: str = "qwen/qwen-2.5-vl-7b-instruct:free",
        *,
        api_key: str | None = None,
        max_new_tokens: int = 512,
        debug: bool = False,
    ) -> None:
        self.model_id = model_id
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.max_new_tokens = int(max_new_tokens)
        self.debug = debug
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is required for provider=openrouter")

    def refine(self, image, prompt: str) -> dict[str, Any]:
        """Ask OpenRouter to refine one crop and return the parsed JSON."""
        import urllib.error
        import urllib.request

        payload = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "system",
                    "content": VLM_LAYOUT_REFINEMENT_PROMPT,
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _image_to_data_url(image)}},
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
            "max_tokens": self.max_new_tokens,
            "temperature": 0,
        }
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/capra/RAG-project",
                "X-Title": "layout-pdf-rag-doclaynet-refinement",
            },
            method="POST",
        )

        if self.debug:
            print(
                "[vlm] sending OpenRouter request "
                f"model={self.model_id} max_tokens={self.max_new_tokens}"
            )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenRouter request failed: {exc.code} {error_body}") from exc

        completion = json.loads(body)
        text = _coerce_response_text(completion["choices"][0]["message"].get("content"))

        if self.debug:
            print(f"[vlm] OpenRouter response received chars={len(text)}")

        return parse_vlm_json(text)


class FireworksVLRefiner:
    """Call a Fireworks AI-hosted VLM and parse its JSON refinement plan."""

    def __init__(
        self,
        model_id: str = "accounts/fireworks/models/llama-v3p2-11b-vision-instruct",
        *,
        api_key: str | None = None,
        max_new_tokens: int = 512,
        debug: bool = False,
    ) -> None:
        self.model_id = "accounts/fireworks/models/" + str(model_id)
        self.api_key = api_key or os.getenv("FIREWORKS_API_KEY")
        self.max_new_tokens = int(max_new_tokens)
        self.debug = debug
        if not self.api_key:
            raise ValueError("FIREWORKS_API_KEY is required for provider=fireworks")

    def refine(self, image, prompt: str) -> dict[str, Any]:
        """Ask Fireworks AI to refine one crop and return the parsed JSON."""
        import urllib.error
        import urllib.request

        payload = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "system",
                    "content": VLM_LAYOUT_REFINEMENT_PROMPT,
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _image_to_data_url(image)}},
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
            "max_tokens": self.max_new_tokens,
            "temperature": 0,
        }
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            "https://api.fireworks.ai/inference/v1/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/137.0 Safari/537.36"
                ),
                "HTTP-Referer": "https://github.com/capra/RAG-project",
                "X-Title": "layout-pdf-rag-doclaynet-refinement",
            },
            method="POST",
        )

        if self.debug:
            print(
                "[vlm] sending Fireworks request "
                f"model={self.model_id} max_tokens={self.max_new_tokens}"
            )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            print("ERROR BODY:")
            print(error_body)
            raise RuntimeError(f"Fireworks request failed: {exc.code} {error_body}") from exc

        completion = json.loads(body)
        message = completion["choices"][0]["message"]

        text = (
            message.get("content")
            or message.get("reasoning_content")
            or ""
        )
        
        print("TEXT LENGTH:", len(text))
        print(text[:1000])

        if self.debug:
            print(f"[vlm] Fireworks response received chars={len(text)}")

        return parse_vlm_json(text)


class OllamaVLRefiner:
    """Call a local Ollama vision model and parse its JSON refinement plan."""

    def __init__(
        self,
        model_id: str = "llava:7b",
        *,
        base_url: str | None = None,
        max_new_tokens: int = 256,
        debug: bool = False,
    ) -> None:
        self.model_id = model_id
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        self.max_new_tokens = int(max_new_tokens)
        self.debug = debug

    def refine(self, image, prompt: str) -> dict[str, Any] | list[dict[str, Any]]:
        """Ask Ollama to refine one page image and return parsed JSON."""
        import urllib.error
        import urllib.request

        payload = {
            "model": self.model_id,
            "prompt": f"{VLM_LAYOUT_REFINEMENT_PROMPT}\n\n{prompt}",
            "images": [_image_to_base64_png(image)],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_predict": self.max_new_tokens,
                "num_ctx": 4096,
            },
        }
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        if self.debug:
            print(
                "[vlm] sending Ollama request "
                f"model={self.model_id} base_url={self.base_url} max_tokens={self.max_new_tokens}"
            )

        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama request failed: {exc.code} {error_body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Ollama request failed: {exc}. Is Ollama running at {self.base_url}?"
            ) from exc

        completion = json.loads(body)
        text = _coerce_response_text(completion.get("response"))

        if self.debug:
            print(f"[vlm] Ollama response received chars={len(text)}")

        return parse_vlm_json(text)


class HuggingFaceRemoteVLRefiner:
    """Call a Hugging Face Inference Provider VLM and parse its JSON plan."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        *,
        inference_provider: str = "auto",
        token: str | None = None,
        max_new_tokens: int = 512,
        timeout: float = 120.0,
        debug: bool = False,
    ) -> None:
        self.model_id = model_id
        self.inference_provider = inference_provider or "auto"
        self.token = token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        self.max_new_tokens = int(max_new_tokens)
        self.timeout = float(timeout)
        self.debug = debug
        self._client = None
        if not self.token:
            raise ValueError(
                "HF_TOKEN or HUGGINGFACEHUB_API_TOKEN is required for provider=huggingface-remote"
            )

    def _client_instance(self):
        """Lazy-init the Hugging Face InferenceClient."""
        if self._client is None:
            from huggingface_hub import InferenceClient

            self._client = InferenceClient(
                model=self.model_id,
                provider=self.inference_provider,
                token=self.token,
                timeout=self.timeout,
            )
        return self._client

    def refine(self, image, prompt: str) -> dict[str, Any]:
        """Ask a hosted HF VLM to refine one page image and return parsed JSON."""
        client = self._client_instance()
        messages = [
            {"role": "system", "content": VLM_LAYOUT_REFINEMENT_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _image_to_data_url(image)}},
                    {"type": "text", "text": prompt},
                ],
            },
        ]

        if self.debug:
            print(
                "[vlm] sending HuggingFace remote request "
                f"model={self.model_id} inference_provider={self.inference_provider} "
                f"max_tokens={self.max_new_tokens}"
            )

        try:
            output = client.chat_completion(
                messages=messages,
                max_tokens=self.max_new_tokens,
                temperature=0,
            )
        except Exception as exc:
            raise RuntimeError(f"HuggingFace remote request failed: {exc}") from exc

        text = _coerce_response_text(output.choices[0].message.content)

        if self.debug:
            print(f"[vlm] HuggingFace remote response received chars={len(text)}")

        return parse_vlm_json(text)
