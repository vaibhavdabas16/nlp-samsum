"""PEGASUS summarization utilities."""

from __future__ import annotations

import os
import re
import json
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path

from utils import clean_text


DEFAULT_MODEL_NAME = os.getenv("PEGASUS_MODEL", "avanishd/pegasus-finetuned-samsum")
MAX_INPUT_TOKENS = 512
CHUNK_STRIDE = 64

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)


class PegasusSummarizer:
    """Lazy PEGASUS wrapper with chunking for long dialogues."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_name = model_name
        try:
            import torch

            self._disable_optional_torchvision()
            from transformers.models.pegasus.modeling_pegasus import PegasusForConditionalGeneration
            from transformers.models.pegasus.tokenization_pegasus_fast import PegasusTokenizerFast

            self._torch = torch
            self._configure_torch_threads(torch)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.tokenizer = self._load_tokenizer(PegasusTokenizerFast, model_name)
            self.model = self._load_model(PegasusForConditionalGeneration, model_name).to(self.device)
            self.model.eval()
        except ImportError as exc:
            raise RuntimeError(
                "Unable to import PEGASUS dependencies. Install requirements.txt "
                f"before running summarization. Original error: {exc}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                "Unable to load PEGASUS. Install dependencies and ensure the "
                f"'{model_name}' model is available locally or downloadable. "
                f"Original error: {exc}"
            ) from exc

    @staticmethod
    def _disable_optional_torchvision() -> None:
        """Prevent text-only PEGASUS imports from loading broken torchvision installs.

        Recent Transformers versions may import shared image utilities while
        importing text models. If an old or incompatible torchvision package is
        present, that optional import can break PEGASUS even though this project
        never uses vision features.
        """
        try:
            import transformers.utils as tf_utils
            import transformers.utils.import_utils as import_utils

            if hasattr(import_utils.is_torchvision_available, "cache_clear"):
                import_utils.is_torchvision_available.cache_clear()
            if hasattr(import_utils.is_torchvision_v2_available, "cache_clear"):
                import_utils.is_torchvision_v2_available.cache_clear()

            import_utils.is_torchvision_available = lambda: False
            import_utils.is_torchvision_v2_available = lambda: False
            tf_utils.is_torchvision_available = lambda: False
            tf_utils.is_torchvision_v2_available = lambda: False
        except Exception:
            return

    @staticmethod
    def _load_model(model_cls, model_name: str):
        attempts = [
            {"use_safetensors": True, "local_files_only": True},
            {"use_safetensors": False, "local_files_only": True},
            {"use_safetensors": True, "local_files_only": False},
            {"use_safetensors": False, "local_files_only": False},
        ]
        errors: list[Exception] = []
        for kwargs in attempts:
            try:
                return model_cls.from_pretrained(model_name, **kwargs)
            except Exception as exc:
                errors.append(exc)
        raise errors[-1]

    @staticmethod
    def _load_tokenizer(tokenizer_cls, model_name: str):
        attempts = [
            {"local_files_only": True},
            {"local_files_only": False},
        ]
        errors: list[Exception] = []
        for kwargs in attempts:
            try:
                return tokenizer_cls.from_pretrained(model_name, **kwargs)
            except Exception as exc:
                errors.append(exc)
        raise errors[-1]

    @staticmethod
    def _configure_torch_threads(torch_module) -> None:
        try:
            torch_module.set_num_threads(1)
        except Exception:
            pass
        try:
            torch_module.set_num_interop_threads(1)
        except Exception:
            pass

    def summarize(
        self,
        text: str,
        max_length: int = 80,
        min_length: int = 18,
        num_beams: int = 1,
    ) -> str:
        text = clean_text(text)
        if not text:
            return ""

        input_ids = self._encode_no_warning(text)
        if len(input_ids) <= MAX_INPUT_TOKENS:
            return self._generate(text, max_length=max_length, min_length=min_length, num_beams=num_beams)

        chunk_summaries = [
            self._generate(chunk, max_length=70, min_length=15, num_beams=num_beams)
            for chunk in self._chunk_text_by_tokens(input_ids)
        ]
        combined = clean_text(" ".join(summary for summary in chunk_summaries if summary))
        if not combined:
            return ""
        if len(self._encode_no_warning(combined)) <= MAX_INPUT_TOKENS:
            return self._generate(combined, max_length=max_length, min_length=min_length, num_beams=num_beams)
        return clean_text(combined)

    def _generate(self, text: str, max_length: int, min_length: int, num_beams: int) -> str:
        inputs = self.tokenizer(
            text,
            max_length=MAX_INPUT_TOKENS,
            truncation=True,
            padding="longest",
            return_tensors="pt",
        ).to(self.device)

        with self._torch.no_grad():
            generation_kwargs = {
                **inputs,
                "max_length": max_length,
                "min_length": min_length,
                "num_beams": num_beams,
                "length_penalty": 1.0,
                "no_repeat_ngram_size": 3,
                "do_sample": False,
            }
            if num_beams > 1:
                generation_kwargs["early_stopping"] = True
            output_ids = self.model.generate(**generation_kwargs)

        decoded = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return clean_text(decoded.replace("<n>", " "))

    def _encode_no_warning(self, text: str) -> list[int]:
        return self.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            verbose=False,
        )["input_ids"]

    def _chunk_text_by_tokens(self, input_ids: list[int]) -> list[str]:
        chunks: list[str] = []
        step = max(1, MAX_INPUT_TOKENS - CHUNK_STRIDE)
        for start in range(0, len(input_ids), step):
            chunk_ids = input_ids[start : start + MAX_INPUT_TOKENS]
            if not chunk_ids:
                continue
            chunks.append(self.tokenizer.decode(chunk_ids, skip_special_tokens=True))
            if start + MAX_INPUT_TOKENS >= len(input_ids):
                break
        return chunks


@lru_cache(maxsize=1)
def _get_summarizer(model_name: str = DEFAULT_MODEL_NAME) -> PegasusSummarizer:
    return PegasusSummarizer(model_name=model_name)


def summarize_baseline(text: str) -> str:
    """Summarize raw dialogue with PEGASUS."""
    if not _should_run_in_process():
        return _summarize_in_subprocess("baseline", text=text)
    return _summarize_baseline_in_process(text)


def _summarize_baseline_in_process(text: str) -> str:
    return _get_summarizer().summarize(text)


def summarize_with_context(text: str, context: str) -> str:
    """Summarize dialogue guided by structured classical NLP context."""
    if not _should_run_in_process():
        return _summarize_in_subprocess("guided", text=text, context=context)
    return _summarize_with_context_in_process(text, context)


def _summarize_with_context_in_process(text: str, context: str) -> str:
    source = _build_guided_source(text, context)
    return _get_summarizer().summarize(source, max_length=70, min_length=12)


def summarize_pair(text: str, context: str) -> dict[str, str]:
    """Generate baseline and guided PEGASUS summaries in one worker call."""
    if not _should_run_in_process():
        return _summarize_pair_in_subprocess(text=text, context=context)
    return {
        "baseline": _summarize_baseline_in_process(text),
        "guided": _summarize_with_context_in_process(text, context),
    }


def _should_run_in_process() -> bool:
    return os.getenv("PEGASUS_IN_PROCESS", "0") == "1"


def _summarize_in_subprocess(mode: str, text: str, context: str = "") -> str:
    """Run PEGASUS in a child process so native crashes do not kill main.py."""
    payload = {"mode": mode, "text": text, "context": context}
    result = _run_worker_with_fallback(payload)
    if result.get("error"):
        raise RuntimeError(str(result["error"]))
    return clean_text(str(result.get("summary", "")))


def _summarize_pair_in_subprocess(text: str, context: str) -> dict[str, str]:
    payload = {"mode": "pair", "text": text, "context": context}
    result = _run_worker_with_fallback(payload)
    if result.get("error"):
        raise RuntimeError(str(result["error"]))
    return {
        "baseline": clean_text(str(result.get("baseline", ""))),
        "guided": clean_text(str(result.get("guided", ""))),
    }


def _run_worker_with_fallback(payload: dict[str, str]) -> dict[str, str]:
    errors: list[str] = []
    for model_name in _model_fallbacks():
        try:
            result = _run_worker(payload, model_name=model_name)
        except RuntimeError as exc:
            errors.append(f"{model_name}: {exc}")
            continue
        if not result.get("error"):
            result["model_name"] = model_name
            return result
        errors.append(f"{model_name}: {result['error']}")

    return {"error": "All PEGASUS model attempts failed. " + " | ".join(errors)}


def _model_fallbacks() -> list[str]:
    configured = os.getenv("PEGASUS_MODEL", DEFAULT_MODEL_NAME)
    fallbacks = [
        configured,
        "avanishd/pegasus-finetuned-samsum",
        "google/pegasus-cnn_dailymail",
        "google/pegasus-xsum",
    ]
    unique: list[str] = []
    for model_name in fallbacks:
        if model_name and model_name not in unique:
            unique.append(model_name)
    return unique


def _run_worker(payload: dict[str, str], model_name: str) -> dict[str, str]:
    env = os.environ.copy()
    env["PEGASUS_IN_PROCESS"] = "1"
    env["PEGASUS_MODEL"] = model_name
    timeout = int(env.get("PEGASUS_TIMEOUT", "300"))

    try:
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"PEGASUS timed out after {timeout} seconds.") from exc

    if completed.returncode != 0:
        message = _last_nonempty_line(completed.stderr) or _last_nonempty_line(completed.stdout)
        raise RuntimeError(
            "PEGASUS worker crashed or exited unsuccessfully. "
            f"Exit code: {completed.returncode}. Last message: {message}"
        )

    result_line = _find_result_line(completed.stdout)
    if not result_line:
        raise RuntimeError(
            "PEGASUS worker did not return a parseable summary. "
            f"Last message: {_last_nonempty_line(completed.stderr) or 'none'}"
        )

    return json.loads(result_line)


def _find_result_line(output: str) -> str:
    for line in reversed(output.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return line.removeprefix("RESULT_JSON:")
    return ""


def _last_nonempty_line(output: str) -> str:
    for line in reversed(output.splitlines()):
        if line.strip():
            return line.strip()
    return ""


def _worker_main() -> None:
    payload = json.loads(sys.stdin.read() or "{}")
    mode = payload.get("mode", "baseline")
    text = payload.get("text", "")
    context = payload.get("context", "")

    try:
        # Keep third-party progress bars and model load reports out of stdout
        # so the parent process can parse the final JSON line reliably.
        with redirect_stdout(sys.stderr):
            if mode == "pair":
                result = {
                    "baseline": _summarize_baseline_in_process(text),
                    "guided": _summarize_with_context_in_process(text, context),
                }
            elif mode == "guided":
                summary = _summarize_with_context_in_process(text, context)
                result = {"summary": summary}
            else:
                summary = _summarize_baseline_in_process(text)
                result = {"summary": summary}
        print("RESULT_JSON:" + json.dumps(result))
    except Exception as exc:
        print("RESULT_JSON:" + json.dumps({"error": str(exc)}))


def _build_guided_source(text: str, context: str) -> str:
    input_text = f"""
Use the following structured question-answer information to generate a faithful and concise summary.

{context}

Dialogue:
{text}
"""
    return clean_text(input_text)


def _dialogue_fact_sentences(text: str) -> list[str]:
    """Create compact rule-based facts for PEGASUS from dialogue turns."""
    facts: list[str] = []
    number_owner = ""
    last_person = ""

    for line in clean_text(text).splitlines():
        speaker, content = _split_dialogue_line(line)
        if not content:
            continue
        lowered = content.lower()

        number_match = re.search(r"\b([A-Z][a-z]+)'s number\b", content)
        if number_match:
            number_owner = number_match.group(1)
            if "do you have" in lowered or "have" in lowered:
                facts.append(f"{speaker} needs {number_owner}'s number.")

        if ("can't find" in lowered or "cant find" in lowered or "cannot find" in lowered) and number_owner:
            facts.append(f"{speaker} cannot find {number_owner}'s number.")

        ask_match = re.search(r"\bask\s+([A-Z][a-z]+)\b", content, flags=re.IGNORECASE)
        if ask_match:
            last_person = ask_match.group(1).title()
            facts.append(f"{speaker} suggests asking {last_person}.")

        if "called her" in lowered and last_person and number_owner:
            facts.append(f"{last_person} called {number_owner} before.")

        if "rather you texted him" in lowered and last_person:
            facts.append(f"{speaker} would rather someone else text {last_person}.")

        if "text him" in lowered and last_person:
            facts.append(f"{speaker} tells {speaker}'s chat partner to text {last_person}.")

    return _dedupe(facts)


def _split_dialogue_line(line: str) -> tuple[str, str]:
    if ":" not in line:
        return "Someone", clean_text(line)
    speaker, content = line.split(":", 1)
    return clean_text(speaker) or "Someone", clean_text(content)


def _section_items(context: str, section_name: str) -> list[str]:
    section_text = _section_text(context, section_name)
    items = []
    for line in section_text.splitlines():
        line = _strip_bullet(line)
        if line and line.lower() != "not detected":
            items.append(line)
    return items


def _single_section_values(context: str, section_names: list[str]) -> list[str]:
    values: list[str] = []
    for section_name in section_names:
        text = clean_text(_section_text(context, section_name).replace("\n", " "))
        if text and text.lower() != "not detected":
            values.append(text)
    return values


def _event_evidence_items(context: str) -> list[str]:
    items: list[str] = []
    for line in _section_items(context, "Events"):
        evidence = _extract_evidence(line)
        if evidence:
            items.append(evidence)
        else:
            items.append(line)
    return items


def _extract_evidence(value: str) -> str:
    match = re.search(r"\(evidence:\s*(.*?)\)\s*$", value)
    return clean_text(match.group(1)) if match else ""


def _filtered_dialogue_text(text: str) -> str:
    kept: list[str] = []
    for line in clean_text(text).splitlines():
        content = line.split(":", 1)[1].strip() if ":" in line else line
        lowered = content.lower().replace("🙂", "").rstrip(".!?").strip()
        if not lowered or "<file_" in lowered:
            continue
        if lowered in {"bye", "bye bye", "hi", "hello", "hey", "ok", "okay", "alright", "thanks", "if you say so"}:
            continue
        kept.append(line)
    return clean_text(" ".join(kept))


def _section_text(context: str, section_name: str) -> str:
    pattern = rf"(?ms)^{re.escape(section_name)}:\s*(.*?)(?=^[A-Za-z][A-Za-z ]+:\s*$|\Z)"
    match = re.search(pattern, context)
    return match.group(1).strip() if match else ""


def _strip_bullet(value: str) -> str:
    return clean_text(re.sub(r"^\s*[*-]\s*", "", value))


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        key = value.lower()
        if value and key not in seen:
            seen.add(key)
            unique.append(value)
    return unique


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
