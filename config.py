"""Shared project configuration used by the notebooks."""

from pathlib import Path

# Keep the core paths in one place so notebooks do not repeat the same setup.
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Main dataset used throughout the portfolio workflow.
DATA_PATH = DATA_DIR / "Streaming_Dataset.csv"

# Fixed seed for reproducible notebook results.
RANDOM_STATE = 42
