#!/usr/bin/env python3
"""Data loading and preprocessing module for WandB experiment analysis."""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import wandb

from analysis.config import (
    WANDB_PROJECT, WANDB_TAG, DATA_DIR,
    RUN_PHASE_MAPPING, get_run_metadata, RunMetadata,
    CONNECTOR_LABELS, MODEL_LABELS,
)


@dataclass
class ExperimentRun:
    """Structured representation of a single experiment run."""
    name: str
    id: str
    state: str

    # Metadata from config
    phase: str
    model: str
    connector_type: str
    skip_distance: Optional[int]
    research_question: str
    description: str

    # Key metrics
    best_val_loss: Optional[float] = None
    final_train_loss: Optional[float] = None
    final_val_loss: Optional[float] = None
    wikitext2_pre: Optional[float] = None
    wikitext2_post: Optional[float] = None

    # Training info
    runtime_seconds: Optional[float] = None
    epochs: Optional[int] = None
    learning_rate: Optional[float] = None

    # Memory/efficiency
    gpu_mem_allocated_gb: Optional[float] = None

    # Full config and summary (for advanced queries)
    config: Dict[str, Any] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)

    # Training history (time series)
    history: Optional[pd.DataFrame] = None

    @property
    def runtime_minutes(self) -> Optional[float]:
        """Runtime in minutes."""
        return self.runtime_seconds / 60 if self.runtime_seconds else None

    @property
    def runtime_hours(self) -> Optional[float]:
        """Runtime in hours."""
        return self.runtime_seconds / 3600 if self.runtime_seconds else None

    @property
    def wikitext2_delta(self) -> Optional[float]:
        """Change in WikiText-2 loss (post - pre). Negative is improvement."""
        if self.wikitext2_post is not None and self.wikitext2_pre is not None:
            return self.wikitext2_post - self.wikitext2_pre
        return None

    @property
    def connector_label(self) -> str:
        """Human-readable connector label."""
        return CONNECTOR_LABELS.get(self.connector_type, self.connector_type)

    @property
    def model_label(self) -> str:
        """Human-readable model label."""
        return MODEL_LABELS.get(self.model, self.model)

    @property
    def is_successful(self) -> bool:
        """Whether the run converged successfully (val loss < 5.0)."""
        return self.best_val_loss is not None and self.best_val_loss < 5.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for DataFrame creation."""
        return {
            "name": self.name,
            "id": self.id,
            "state": self.state,
            "phase": self.phase,
            "model": self.model,
            "connector_type": self.connector_type,
            "skip_distance": self.skip_distance,
            "research_question": self.research_question,
            "description": self.description,
            "best_val_loss": self.best_val_loss,
            "final_train_loss": self.final_train_loss,
            "final_val_loss": self.final_val_loss,
            "wikitext2_pre": self.wikitext2_pre,
            "wikitext2_post": self.wikitext2_post,
            "wikitext2_delta": self.wikitext2_delta,
            "runtime_seconds": self.runtime_seconds,
            "runtime_minutes": self.runtime_minutes,
            "runtime_hours": self.runtime_hours,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "gpu_mem_allocated_gb": self.gpu_mem_allocated_gb,
            "connector_label": self.connector_label,
            "model_label": self.model_label,
            "is_successful": self.is_successful,
        }


class ExperimentDataLoader:
    """Loads and manages experiment data from WandB."""

    def __init__(self, project: str = WANDB_PROJECT, tag: str = WANDB_TAG):
        self.project = project
        self.tag = tag
        self._api: Optional[wandb.Api] = None
        self._runs: List[ExperimentRun] = []
        self._df: Optional[pd.DataFrame] = None

    @property
    def api(self) -> wandb.Api:
        """Lazy initialization of WandB API."""
        if self._api is None:
            self._api = wandb.Api()
        return self._api

    def fetch_runs(self, force_refresh: bool = False) -> List[ExperimentRun]:
        """
        Fetch all runs with the configured tag from WandB.

        Args:
            force_refresh: If True, refetch even if data is cached.

        Returns:
            List of ExperimentRun objects.
        """
        if self._runs and not force_refresh:
            return self._runs

        print(f"Fetching runs from WandB project '{self.project}' with tag '{self.tag}'...")
        raw_runs = self.api.runs(self.project, filters={"tags": self.tag})
        print(f"Found {len(raw_runs)} runs")

        self._runs = []
        for raw_run in raw_runs:
            exp_run = self._parse_run(raw_run)
            if exp_run:
                self._runs.append(exp_run)

        # Reset DataFrame cache
        self._df = None

        print(f"Parsed {len(self._runs)} runs successfully")
        return self._runs

    def _parse_run(self, raw_run) -> Optional[ExperimentRun]:
        """Parse a WandB run into an ExperimentRun object."""
        name = raw_run.name
        config = dict(raw_run.config)
        summary = dict(raw_run.summary)

        # Get metadata from mapping, or create default
        metadata = get_run_metadata(name)
        if metadata is None:
            # Try to infer metadata from config
            model = config.get("model", "unknown")
            connector = config.get("connector_type", "unknown")
            skip_dist = config.get("skip_distance")

            # Infer phase from name patterns
            if name.startswith("exp"):
                phase = "phase2"
            elif name.startswith("baseline"):
                phase = "phase3"
            elif name.startswith("llama"):
                phase = "phase4"
            elif name.startswith("qwen3"):
                phase = "phase5"
            else:
                phase = "unknown"

            metadata = RunMetadata(
                phase=phase,
                model=model,
                connector_type=connector,
                skip_distance=skip_dist,
                research_question="unknown",
                description=f"Auto-parsed: {name}",
            )

        return ExperimentRun(
            name=name,
            id=raw_run.id,
            state=raw_run.state,
            phase=metadata.phase,
            model=metadata.model,
            connector_type=metadata.connector_type,
            skip_distance=metadata.skip_distance,
            research_question=metadata.research_question,
            description=metadata.description,
            best_val_loss=summary.get("best_val_loss"),
            final_train_loss=summary.get("train/epoch_loss"),
            final_val_loss=summary.get("val/epoch_loss"),
            wikitext2_pre=summary.get("ref/pre/wikitext2_val_loss"),
            wikitext2_post=summary.get("ref/post/wikitext2_val_loss"),
            runtime_seconds=summary.get("_runtime"),
            epochs=config.get("epochs"),
            learning_rate=config.get("learning_rate"),
            gpu_mem_allocated_gb=summary.get("system/gpu_mem_allocated_gb"),
            config=config,
            summary=summary,
        )

    def get_dataframe(self, force_refresh: bool = False) -> pd.DataFrame:
        """
        Get all runs as a pandas DataFrame.

        Args:
            force_refresh: If True, refetch from WandB.

        Returns:
            DataFrame with all runs and their metrics.
        """
        if self._df is not None and not force_refresh:
            return self._df

        if not self._runs or force_refresh:
            self.fetch_runs(force_refresh)

        rows = [run.to_dict() for run in self._runs]
        self._df = pd.DataFrame(rows)
        return self._df

    def get_runs_by_phase(self, phase: str) -> List[ExperimentRun]:
        """Get all runs for a specific phase."""
        if not self._runs:
            self.fetch_runs()
        return [r for r in self._runs if r.phase == phase]

    def get_runs_by_model(self, model: str) -> List[ExperimentRun]:
        """Get all runs for a specific model."""
        if not self._runs:
            self.fetch_runs()
        return [r for r in self._runs if r.model == model]

    def get_runs_by_connector(self, connector: str) -> List[ExperimentRun]:
        """Get all runs for a specific connector type."""
        if not self._runs:
            self.fetch_runs()
        return [r for r in self._runs if r.connector_type == connector]

    def get_runs_by_question(self, question: str) -> List[ExperimentRun]:
        """Get all runs for a specific research question."""
        if not self._runs:
            self.fetch_runs()
        return [r for r in self._runs if r.research_question == question]

    def get_successful_runs(self) -> List[ExperimentRun]:
        """Get all successful (converged) runs."""
        if not self._runs:
            self.fetch_runs()
        return [r for r in self._runs if r.is_successful]

    def filter_dataframe(
        self,
        phase: Optional[str] = None,
        model: Optional[str] = None,
        connector: Optional[str] = None,
        question: Optional[str] = None,
        successful_only: bool = False,
    ) -> pd.DataFrame:
        """
        Filter the DataFrame by various criteria.

        Args:
            phase: Filter by phase (e.g., "phase2", "phase3").
            model: Filter by model (e.g., "qwen3", "llama").
            connector: Filter by connector type (e.g., "lora", "ffn").
            question: Filter by research question.
            successful_only: If True, only include converged runs.

        Returns:
            Filtered DataFrame.
        """
        df = self.get_dataframe()

        if phase:
            df = df[df["phase"] == phase]
        if model:
            df = df[df["model"] == model]
        if connector:
            df = df[df["connector_type"] == connector]
        if question:
            df = df[df["research_question"] == question]
        if successful_only:
            df = df[df["is_successful"] == True]

        return df

    def load_history(self, run_name: str) -> Optional[pd.DataFrame]:
        """
        Load the training history for a specific run.

        Args:
            run_name: Name of the run.

        Returns:
            DataFrame with training history, or None if not found.
        """
        if not self._runs:
            self.fetch_runs()

        run = next((r for r in self._runs if r.name == run_name), None)
        if not run:
            return None

        # Try to fetch from WandB if not cached
        if run.history is None:
            try:
                raw_run = self.api.run(f"{self.project}/{run.id}")
                history = raw_run.history(pandas=True)
                run.history = history
            except Exception as e:
                print(f"Warning: Could not fetch history for {run_name}: {e}")
                return None

        return run.history

    def save_to_cache(self, cache_dir: Path = DATA_DIR) -> None:
        """Save fetched data to local cache."""
        cache_dir.mkdir(parents=True, exist_ok=True)

        df = self.get_dataframe()
        df.to_csv(cache_dir / "runs_summary.csv", index=False)
        print(f"Saved summary to {cache_dir / 'runs_summary.csv'}")

        # Save full data as JSON
        runs_data = []
        for run in self._runs:
            run_dict = run.to_dict()
            run_dict["config"] = run.config
            run_dict["summary"] = run.summary
            runs_data.append(run_dict)

        with open(cache_dir / "runs_full.json", "w") as f:
            json.dump(runs_data, f, indent=2, default=str)
        print(f"Saved full data to {cache_dir / 'runs_full.json'}")

    def load_from_cache(self, cache_dir: Path = DATA_DIR) -> bool:
        """
        Load data from local cache instead of WandB.

        Returns:
            True if cache was loaded successfully, False otherwise.
        """
        csv_path = cache_dir / "runs_summary.csv"
        json_path = cache_dir / "runs_full.json"

        if not csv_path.exists() or not json_path.exists():
            return False

        self._df = pd.read_csv(csv_path)

        with open(json_path) as f:
            runs_data = json.load(f)

        self._runs = []
        for data in runs_data:
            run = ExperimentRun(
                name=data["name"],
                id=data.get("id", ""),
                state=data.get("state", "unknown"),
                phase=data["phase"],
                model=data["model"],
                connector_type=data["connector_type"],
                skip_distance=data.get("skip_distance"),
                research_question=data["research_question"],
                description=data["description"],
                best_val_loss=data.get("best_val_loss"),
                final_train_loss=data.get("final_train_loss"),
                final_val_loss=data.get("final_val_loss"),
                wikitext2_pre=data.get("wikitext2_pre"),
                wikitext2_post=data.get("wikitext2_post"),
                runtime_seconds=data.get("runtime_seconds"),
                epochs=data.get("epochs"),
                learning_rate=data.get("learning_rate"),
                gpu_mem_allocated_gb=data.get("gpu_mem_allocated_gb"),
                config=data.get("config", {}),
                summary=data.get("summary", {}),
            )
            self._runs.append(run)

        print(f"Loaded {len(self._runs)} runs from cache")
        return True


# Convenience functions for quick access
def load_experiment_data(use_cache: bool = True) -> Tuple[pd.DataFrame, List[ExperimentRun]]:
    """
    Load experiment data from WandB or cache.

    Args:
        use_cache: If True, try to load from cache first.

    Returns:
        Tuple of (DataFrame, list of ExperimentRun objects).
    """
    loader = ExperimentDataLoader()

    if use_cache and loader.load_from_cache():
        return loader.get_dataframe(), loader._runs

    loader.fetch_runs()
    loader.save_to_cache()
    return loader.get_dataframe(), loader._runs


def get_summary_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """Get summary statistics from the experiment data."""
    return {
        "total_runs": len(df),
        "successful_runs": df["is_successful"].sum(),
        "runs_by_phase": df.groupby("phase").size().to_dict(),
        "runs_by_model": df.groupby("model").size().to_dict(),
        "runs_by_connector": df.groupby("connector_type").size().to_dict(),
        "best_val_loss_overall": df["best_val_loss"].min(),
        "best_run": df.loc[df["best_val_loss"].idxmin(), "name"] if not df.empty else None,
    }


if __name__ == "__main__":
    # Test the data loader
    print("=" * 60)
    print("Testing Data Loader")
    print("=" * 60)

    df, runs = load_experiment_data(use_cache=False)

    print(f"\nLoaded {len(runs)} runs")
    print(f"\nDataFrame shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")

    stats = get_summary_statistics(df)
    print(f"\nSummary Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("\n" + "=" * 60)
    print("Sample of successful runs:")
    print("=" * 60)
    successful = df[df["is_successful"]].sort_values("best_val_loss")
    print(successful[["name", "model", "connector_type", "best_val_loss", "wikitext2_post"]].head(10))
