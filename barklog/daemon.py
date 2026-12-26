"""The listening loop: windows in, bouts out."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path

import numpy as np

from .capture import Window, write_wav
from .classify import HOP, SAMPLE_RATE, Result
from .config import Config
from .events import Bout, BoutTracker
from .notify import Notifier
from .store import Store

log = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 30
SESSION_GAP_SECONDS = 60
CALIBRATION_FLOOR = 0.05


class ClipRecorder:
    """Keeps recent audio in memory and writes one WAV per bout. Opt-in only."""

    BEFORE = 2.0
    LONGEST = 60.0

    def __init__(self, folder: Path):
        self.folder = folder
        self._recent: deque[tuple[float, np.ndarray]] = deque()
        self._clip: list[np.ndarray] | None = None

    def feed(self, window: Window) -> None:
        # Consecutive windows overlap; the last hop is the new part.
        block = (window.end, window.samples[-HOP:].copy())
        self._recent.append(block)
        while window.end - self._recent[0][0] > self.BEFORE:
            self._recent.popleft()
        if self._clip is not None and len(self._clip) * HOP < self.LONGEST * SAMPLE_RATE:
            self._clip.append(block[1])

    def started(self) -> None:
        self._clip = [samples for _, samples in self._recent]

    def ended(self, bout: Bout) -> None:
        if self._clip is None:
            return
        clip, self._clip = self._clip, None
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        name = datetime.fromtimestamp(bout.start).strftime("bark-%Y%m%d-%H%M%S.wav")
        write_wav(self.folder / name, np.concatenate(clip))


def listen(
    windows: Iterable[Window],
    classify: Callable[[np.ndarray], Result],
    config: Config,
    store: Store,
    notifier: Notifier,
    calibrate: bool = False,
) -> None:
    """Run until the source ends or raises. Bouts are stored as they grow,
    so a power cut loses at most the last window."""
    tracker = BoutTracker(config.detection)
    clips = ClipRecorder(config.clips_dir) if config.storage.save_clips else None
    bout_id = 0
    session = None
    first_seen = last_saved = last_seen = 0.0

    def apply(changes) -> None:
        nonlocal bout_id
        for change in changes:
            bout = change.bout
            if change.kind == "started":
                bout_id = store.add_bout(bout)
                log.info("barking started (score %.2f)", bout.peak)
                notifier.started(bout)
                if clips:
                    clips.started()
            elif change.kind == "updated":
                store.update_bout(bout_id, bout)
            else:
                log.info("barking ended after %.0f s, peak %.2f", bout.duration, bout.peak)
                notifier.ended(bout)
                if clips:
                    clips.ended(bout)

    try:
        for window in windows:
            if session is None or not 0 <= window.end - last_seen < SESSION_GAP_SECONDS:
                if session is not None:
                    store.touch_session(session, max(first_seen, last_seen))
                session = store.start_session(window.start)
                first_seen, last_saved = window.start, window.start
            last_seen = window.end
            if window.end - last_saved >= HEARTBEAT_SECONDS:
                store.touch_session(session, window.end)
                last_saved = window.end

            result = classify(window.samples)
            if clips:
                clips.feed(window)
            if calibrate and result.score >= CALIBRATION_FLOOR:
                store.add_calibration(window.start, window.end, result.score, result.top_label)
            apply(tracker.update(window.start, window.end, result.score))
    finally:
        apply(tracker.finish())
        if session is not None:
            store.touch_session(session, last_seen)
