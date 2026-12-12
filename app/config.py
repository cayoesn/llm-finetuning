"""Global configuration settings for llm-finetuning."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Model & strict Q8_0 quantization parity
    base_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    ollama_base_model: str = "qwen2.5:0.5b-instruct-q8_0"
    ollama_finetuned_model: str = "novagear-seller-ft:latest"
    gguf_outtype: str = "q8_0"

    # Runtime endpoints
    ollama_base_url: str = "http://localhost:11434"
    ollama_container_name: str = "llm-finetuning-ollama"
    mlflow_tracking_uri: str = ""
    mlflow_experiment_name: str = "llm-finetuning-novagear-seller"

    # Workspace paths
    project_root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports")

    # Training defaults (calibrated for <=30-min CPU run; scales automatically on CUDA)
    seed: int = 42
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    neftune_noise_alpha: float = 5.0
    sft_epochs: float = 3.0
    sft_learning_rate: float = 2e-4
    dpo_epochs: float = 1.0
    dpo_learning_rate: float = 5e-5
    dpo_beta: float = 0.1
    max_seq_length: int = 512

    def resolve_path(self, path: Path) -> Path:
        """Resolve a relative path against project_root."""
        return path if path.is_absolute() else self.project_root / path


settings = Settings()
