from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class SourceConfig:
    name: str
    type: str
    url: Optional[str] = None
    format: Optional[str] = None
    hf_id: Optional[str] = None
    hf_config: Optional[str] = None
    split: Optional[str] = None
    text_field: Optional[str] = None
    max_rows: Optional[int] = None
    streaming: Optional[bool] = None
    trust_remote_code: Optional[bool] = None


@dataclass
class CorpusConfig:
    min_chars: int = 200
    max_chars: int = 3000
    overlap: int = 200


@dataclass
class SourcesFile:
    data_root: str
    sources: List[SourceConfig]
    corpus: CorpusConfig


@dataclass
class SyntheticConfig:
    enabled: bool
    model_name: str
    max_new_tokens: int
    temperature: float
    top_p: float
    num_questions_per_chunk: int


@dataclass
class TrainingConfig:
    output_dir: str
    num_train_epochs: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    warmup_ratio: float
    weight_decay: float
    logging_steps: int
    save_steps: int
    eval_steps: int
    bf16: bool
    fp16: bool
    gradient_checkpointing: bool
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: List[str]


@dataclass
class TrainFile:
    project_name: str
    data_root: str
    artifacts_root: str
    base_model: str
    tokenizer_name: str
    seed: int
    max_seq_len: int
    system_prompt: str
    synthetic_generation: SyntheticConfig
    training: TrainingConfig
    data_paths: Dict[str, str]


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_sources(path: str | Path) -> SourcesFile:
    raw = _load_yaml(Path(path))
    sources = [SourceConfig(**src) for src in raw["sources"]]
    corpus = CorpusConfig(**raw.get("corpus", {}))
    return SourcesFile(
        data_root=raw["data_root"],
        sources=sources,
        corpus=corpus,
    )


def load_train(path: str | Path) -> TrainFile:
    raw = _load_yaml(Path(path))
    synthetic = SyntheticConfig(**raw["synthetic_generation"])
    training = TrainingConfig(**raw["training"])
    return TrainFile(
        project_name=raw["project_name"],
        data_root=raw["data_root"],
        artifacts_root=raw["artifacts_root"],
        base_model=raw["base_model"],
        tokenizer_name=raw["tokenizer_name"],
        seed=raw["seed"],
        max_seq_len=raw["max_seq_len"],
        system_prompt=raw["system_prompt"],
        synthetic_generation=synthetic,
        training=training,
        data_paths=raw["data_paths"],
    )
