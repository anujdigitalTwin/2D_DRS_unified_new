from __future__ import annotations

import time
from threading import Lock
from typing import Optional, TypedDict


class ReviewSnapshot(TypedDict):
    latest_image: Optional[bytes]
    decision: Optional[str]
    selected_frame_index: Optional[int]
    input_video_path: Optional[str]
    updated_at: float


class ReviewState:
    """
    In-memory state shared between the review UI routes and the DRS pipeline.

    Note: This is per-process. If you run multiple uvicorn workers, each worker
    will have its own ReviewState.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._latest_image: Optional[bytes] = None
        self._decision: Optional[str] = None
        self._selected_frame_index: Optional[int] = None
        self._input_video_path: Optional[str] = None
        self._updated_at: float = 0.0

    def start_review(self, image_bytes: bytes) -> None:
        with self._lock:
            self._latest_image = image_bytes
            self._decision = None
            self._selected_frame_index = None
            self._updated_at = time.time()

    def set_video_path(self, video_path: str) -> None:
        with self._lock:
            self._input_video_path = video_path
            self._updated_at = time.time()

    def set_decision(self, decision: Optional[str]) -> None:
        with self._lock:
            self._decision = decision
            self._updated_at = time.time()

    def set_selected_frame(self, frame_index: Optional[int]) -> None:
        with self._lock:
            self._selected_frame_index = frame_index
            # The pipeline expects this sentinel once a frame is selected.
            self._decision = "reject_with_frame" if frame_index is not None else self._decision
            self._updated_at = time.time()

    def snapshot(self) -> ReviewSnapshot:
        with self._lock:
            return {
                "latest_image": self._latest_image,
                "decision": self._decision,
                "selected_frame_index": self._selected_frame_index,
                "input_video_path": self._input_video_path,
                "updated_at": self._updated_at,
            }


review_state = ReviewState()

