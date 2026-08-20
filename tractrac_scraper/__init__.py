"""Read and collate TracTrac race-tracking exports."""

from .client import RobotsDisallowed, TracTracClient, extract_data_uris
from .convert import convert_directory, discover
from .meta import Meta, fixes_dataframe, leg_splits, load, marks_dataframe
from .mtb import DataType, FrameType, Position, Race, read_mtb

__version__ = "0.1.0"

__all__ = [
    "DataType",
    "FrameType",
    "Meta",
    "Position",
    "Race",
    "RobotsDisallowed",
    "TracTracClient",
    "convert_directory",
    "discover",
    "extract_data_uris",
    "fixes_dataframe",
    "leg_splits",
    "load",
    "marks_dataframe",
    "read_mtb",
]
