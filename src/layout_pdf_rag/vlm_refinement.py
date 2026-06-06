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

ALLOWED_BBOX_ADJUSTMENTS = [
    "keep_original",
    "snap_to_ocr_union",
    "expand_to_include_lines",
    "shrink_to_visible_text",
    "union",
]

VLM_LAYOUT_REFINEMENT_PROMPT = """You refine document-layout detector predictions.

You are given a full page image with candidate layout boxes drawn on it and
candidate box metadata. You must return a strict JSON object only.

Important rules:
- Do not use any ground-truth labels or evaluation results.
- Do not create new boxes.
- Do not output raw pixel coordinates.
- Use only the allowed DocLayNet classes.
- Only review the listed candidate boxes. Other visible boxes are context only.
- Return only decisions that change the detector output.
- If a candidate is already correct, omit it. Do not output keep decisions.
- Use modify only when the existing box is spatially usable but its class is
  wrong, such as Text vs Caption, Text vs Section-header, or Text vs Page-header.
- Do not remove a candidate merely because it is low confidence.
- Use remove only when the candidate has overlaps_with entries and is clearly
  duplicate or spurious. Never remove a low-confidence-only candidate.
- Use OCR fields when present. The ocr_text belongs to that candidate box and
  should help distinguish Caption, Footnote, Page-header, Page-footer, Title,
  Section-header, and ordinary Text. Do not infer missing OCR text as evidence
  that the visual box is wrong.
- Ignore the VLM confidence for detector ranking; confidence is only a
  self-check field in the returned JSON.
- Use the full page context for page-header, page-footer, caption, title,
  section-header, and text decisions.
- Prefer no decision when uncertain.

Allowed DocLayNet classes:
Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture,
Section-header, Table, Text, Title.

DocLayNet class descriptions:
- Caption: Short explanatory text tied to a nearby picture, table, formula, or
  figure; often above or below the referenced object.
- Footnote: Small note text near the bottom of the page or below content, often
  referenced by symbols/numbers.
- Formula: Mathematical equation or formula block, not ordinary paragraph text.
- List-item: A bullet, numbered, or indented list entry.
- Page-footer: Repeated page-bottom material such as page number, running
  footer, copyright, or document footer line.
- Page-header: Repeated page-top material such as running title, document
  section trail, or header line.
- Picture: Photograph, chart image, logo, illustration, map, or non-text visual.
- Section-header: Local section/subsection heading inside the page body.
- Table: Grid, financial statement, tabular rows/columns, or table-like
  aligned data.
- Text: Ordinary paragraph/body prose.
- Title: Main document/page title, usually prominent and not merely a local
  section heading.

Allowed actions:
remove, modify.

Allowed bbox_adjustment values:
keep_original, snap_to_ocr_union, expand_to_include_lines,
shrink_to_visible_text, union.

Return this JSON shape:
{
  "decisions": [
    {
      "box_id": "string",
      "action": "remove|modify",
      "class_name": "one allowed DocLayNet class",
      "confidence": 0.0,
      "bbox_adjustment": "keep_original|snap_to_ocr_union|expand_to_include_lines|shrink_to_visible_text|union|null",
      "reason": "short reason"
    }
  ]
}
"""


VLM_LAYOUT_REFINEMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decisions"],
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "box_id",
                    "action",
                    "class_name",
                    "confidence",
                    "bbox_adjustment",
                    "reason",
                ],
                "properties": {
                    "box_id": {"type": "string"},
                    "action": {"type": "string", "enum": ALLOWED_ACTIONS},
                    "class_name": {
                        "type": "string",
                        "enum": ALLOWED_DOCLAYNET_CLASSES,
                    },
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "bbox_adjustment": {
                        "anyOf": [
                            {"type": "null"},
                            {
                                "type": "string",
                                "enum": ALLOWED_BBOX_ADJUSTMENTS,
                            },
                        ]
                    },
                    "reason": {"type": "string"},
                },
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
        "Refine these full-page layout prediction candidates for DocLayNet scoring.\n"
        f"Page index: {page_index}\n"
        f"Page size: {page_width}x{page_height}\n"
        f"Candidate selection reasons: {source_text}\n"
        "Candidate boxes are detector predictions only, not ground truth.\n"
        "The full page image has candidate boxes drawn with their box_id labels.\n"
        "Output only modify/remove decisions. Omit correct boxes entirely.\n"
        "Remove only candidates with non-empty overlaps_with that are clearly "
        "duplicate/spurious. Never remove low-confidence-only candidates.\n"
        "Use modify only to change a candidate's DocLayNet class.\n"
        "Use ocr_text when present, but do not modify when visual evidence and "
        "OCR are ambiguous.\n"
        f"Candidate boxes:\n{candidate_boxes}"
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
        decisions.append(
            {
                "box_id": box_match.group(1),
                "action": action_match.group(1),
                "class_name": class_match.group(1) if class_match else "Text",
                "confidence": 0.0,
                "bbox_adjustment": None,
                "reason": "recovered from malformed VLM JSON",
            }
        )
    return decisions


def parse_vlm_json(text: str) -> dict[str, Any] | list[dict[str, Any]]:
    """Extract JSON decisions from a VLM response without crashing evaluation."""
    candidate = _extract_json_candidate(text)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as first_error:
        repaired = _repair_common_json_issues(candidate)
        try:
            return json.loads(repaired)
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
        text = completion["choices"][0]["message"]["content"]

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
        text = completion["choices"][0]["message"]["content"]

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
        text = completion.get("response", "")

        if self.debug:
            print(f"[vlm] Ollama response received chars={len(text)}")

        return parse_vlm_json(text)
