from __future__ import annotations

import time
from threading import Lock
from typing import Optional, TypedDict


class AnnotationSnapshot(TypedDict):
    latest_image: Optional[bytes]
    decision: Optional[str]
    data_frame: Optional[int]
    input_video_path: Optional[str]
    updated_at: float


class AnnotationState:
    """
    In-memory state shared between the review UI routes and the DRS pipeline.

    Note: This is per-process. If you run multiple uvicorn workers, each worker
    will have its own ReviewState.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._latest_image: Optional[bytes] = None
        self._decision: Optional[str] = None
        self._data_frame: Optional[int] = None
        self._selected_frame_index: Optional[int] = None
        self._input_video_path: Optional[str] = None
        self._annotated_df: Optional[str] = None  # JSON string of annotated dataframe
        self._updated_at: float = 0.0

    def start_annotation(self, image_bytes: bytes) -> None:
        with self._lock:
            self._latest_image = image_bytes
            self._decision = None
            self._annotated_df = None  # Clear stale data from previous annotation cycles
            self._data_frame = None
            self._updated_at = time.time()

    def start_review(self, image_bytes: bytes) -> None:
        """Alias for start_annotation for compatibility"""
        self.start_annotation(image_bytes)

    def set_video_path(self, video_path: str) -> None:
        with self._lock:
            self._input_video_path = video_path
            self._updated_at = time.time()

    def set_decision(self, decision: Optional[str]) -> None:
        with self._lock:
            self._decision = decision
            self._updated_at = time.time()

    def set_selected_frame(self, new_df: Optional[int]) -> None:
        with self._lock:
            self._selected_frame_index = new_df
            # The pipeline expects this sentinel once a frame is selected.
            self._decision = "reject_with_frame" if new_df is not None else self._decision
            self._updated_at = time.time()

    def set_annotated_df(self, df_json: Optional[str]) -> None:
        """Store the annotated dataframe as JSON string (thread-safe)"""
        with self._lock:
            self._annotated_df = df_json
            self._updated_at = time.time()

    def get_annotated_df(self) -> Optional[str]:
        """Retrieve the annotated dataframe as JSON string"""
        with self._lock:
            return self._annotated_df
    
    def snapshot(self) -> AnnotationSnapshot:
        with self._lock:
            snapshot = {
                "latest_image": self._latest_image,
                "decision": self._decision,
                "data_frame": self._data_frame,
                "input_video_path": self._input_video_path,
                "updated_at": self._updated_at,
            }
            # Add selected_frame_index and annotated_df for compatibility
            snapshot["selected_frame_index"] = self._selected_frame_index
            snapshot["annotated_df"] = self._annotated_df
            return snapshot


annotation_state = AnnotationState()
