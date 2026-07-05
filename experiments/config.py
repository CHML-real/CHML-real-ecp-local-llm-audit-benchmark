from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import random


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


@dataclass(slots=True)
class ExperimentConfig:
    seed: int = int(os.environ.get("ECP_SEED", "42"))
    profile: str = os.environ.get("ECP_PROFILE", "standard")
    n_exp1_chains: int = int(os.environ.get("ECP_EXP1_CHAINS", "12"))
    n_exp3_chains: int = int(os.environ.get("ECP_EXP3_CHAINS", "12"))
    ollama_model: str = os.environ.get("OLLAMA_MODEL", "qwen25-coder-14b-local:latest")
    ollama_url: str = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    store_prompts: bool = os.environ.get("ECP_STORE_PROMPTS", "0") == "1"
    store_raw_outputs: bool = os.environ.get("ECP_STORE_RAW_OUTPUTS", "0") == "1"

    def apply_profile(self) -> "ExperimentConfig":
        if self.profile == "quick":
            self.n_exp1_chains = min(self.n_exp1_chains, 4)
            self.n_exp3_chains = min(self.n_exp3_chains, 4)
        elif self.profile == "advanced":
            self.n_exp1_chains = max(self.n_exp1_chains, 24)
            self.n_exp3_chains = max(self.n_exp3_chains, 24)
        elif self.profile == "paper":
            self.n_exp1_chains = max(self.n_exp1_chains, 64)
            self.n_exp3_chains = max(self.n_exp3_chains, 64)
        return self


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
