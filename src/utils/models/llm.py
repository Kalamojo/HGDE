import boto3
from botocore.config import Config
from pydantic import BaseModel, ValidationError
from dataclasses import dataclass
from pathlib import Path
import json
import threading
from typing import Optional


MAX_TOKENS = 32000 # reply token limit per call

@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_id: str                   # Bedrock model id / inference profile; edit here to try another one
    supports_images: bool
    region: str
    usd_in_per_m: Optional[float]   # USD per million input tokens; None = cost not tracked
    usd_out_per_m: Optional[float]

@dataclass
class Item:
    idx: int            # row in the selected set; labels, feedback triplets and vectors all use this index
    anon_id: str        # the only name the LLM ever sees, e.g. "item_317"
    image_path: Optional[Path] = None
    text: Optional[str] = None          # its written description, with every Pokémon name redacted

@dataclass
class Text:
    text: str

@dataclass
class Image:
    png: bytes
    label: str = ""                 # what llm_calls.jsonl shows instead of the bytes

class StopRun(Exception):
    """Raised by a strategy to end the run cleanly. The round in progress is not saved."""

class BudgetExceeded(StopRun):
    """Spend passed --max-usd."""

class Grouping(BaseModel):
    """The strategy's whole state (saved as schema_round_XX.json); also the round-0 reply format."""
    approach: str = ""
    groups: dict[str, list[str]]        # group name -> anonymous item ids
    notes: str = ""

class UsageLog:
    """Counts calls, tokens and cost, and appends every call to llm_calls.jsonl (images shown by label)."""

    def __init__(self, spec: ModelSpec, log_path: Optional[Path]):
        self.spec, self.log_path = spec, log_path
        self.lock = threading.Lock()        # calls come from several worker threads
        self.calls = self.input_tokens = self.output_tokens = 0

    @property
    def usd(self) -> float:
        """Cost so far (NaN when the model's prices are unknown)."""
        if self.spec.usd_in_per_m is None:
            return float("nan")
        return (self.input_tokens * self.spec.usd_in_per_m + self.output_tokens * self.spec.usd_out_per_m) / 1e6

    def record(self, task: str, parts: list, response: str, usage: dict) -> dict:
        with self.lock:
            self.calls += 1
            self.input_tokens += usage.get("inputTokens", 0)
            self.output_tokens += usage.get("outputTokens", 0)
            prompt = "".join(p.text if isinstance(p, Text) else f"[image {p.label}]" for p in parts)
            row = {"call": self.calls, "task": task, "usage": usage, "prompt": prompt, "response": response}
            if self.log_path:
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return row


def extract_json(text: str) -> dict:
    """The JSON object in a reply, tolerating ```json fences and text around it."""
    json_start = max(0, text.rfind("|||||"))
    text = text[json_start:]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object found in reply")
    return json.loads(text[start:end + 1])


class BedrockClient:
    """One-turn calls through the Bedrock Converse API (the same format for Claude and OpenAI models).
    Rate limits are retried by botocore itself. Any other error ends the run; every finished round is
    saved, so --resume continues from there."""

    def __init__(self, spec: ModelSpec, log_path: Optional[Path] = None, max_usd: Optional[float] = None):
        self.spec, self.max_usd = spec, max_usd
        self.log = UsageLog(spec, log_path)
        self.config = Config(
            read_timeout=900, retries={"max_attempts": 10, "mode": "adaptive"}
        )
        self.runtime = boto3.client("bedrock-runtime", region_name=self.spec.region, config=self.config)

    def complete(self, system: str, parts: list, task: str = "") -> tuple[str, dict]:
        """Send one prompt (Text / Image parts) and return the reply text."""
        if self.max_usd is not None and self.log.usd > self.max_usd:      # False when usd is NaN
            raise BudgetExceeded(f"spent ${self.log.usd:.2f} > --max-usd {self.max_usd}")
        content = [{"text": p.text} if isinstance(p, Text) else {"image": {"format": "png", "source": {"bytes": p.png}}}
                   for p in parts if isinstance(p, Image) or p.text]
        print("prompting...")
        resp = self.runtime.converse(modelId=self.spec.model_id, system=[{"text": system}],
                                     messages=[{"role": "user", "content": content}],
                                     inferenceConfig={"maxTokens": MAX_TOKENS})
        print("got response")
        text = "".join(b["text"] for b in resp["output"]["message"]["content"] if "text" in b)   # skips reasoning
        record = self.log.record(task, parts, text, resp.get("usage", {}))
        return text, record

    def ask(self, parts: list, system_prompt: str, reply_model: type[BaseModel], task: str, check=None) -> tuple[Optional[BaseModel], dict]:
        """One call whose reply must parse as `reply_model` and pass `check(reply)` (an error message or
        None). If not, it is asked once more with the error added. Returns the reply, or None."""
        prompt = parts
        error = None
        for _ in range(2):
            text, record = self.complete(system_prompt, prompt, task=task)
            try:
                reply = reply_model.model_validate(extract_json(text))
                #print("Parsed reply:", reply)
                error = check(reply) if check else None
                #print("Associated  error:", error)
                if error is None:
                    return reply, record
            except (ValueError, ValidationError) as e:
                #print("Bedrock ask error:", e)
                error = str(e)[:1500]
            prompt = parts + [Text(f"\n\nYour previous reply was not valid: {error}\nReply again with only the corrected JSON.")]

        self.log.record(task, parts, error, {})
        return None, {}
