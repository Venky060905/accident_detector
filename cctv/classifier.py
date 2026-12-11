"""Phase 4, stage 2: pretrained clip classifier used as a SECOND OPINION on candidate windows.

Model: HaniaRuby/crash-detector-3dresnet (3D ResNet-18, TorchScript, MIT per its model card).
Input: 16 frames, 112x112, RGB scaled to [0, 1], shape (1, 3, 16, 112, 112). Output: one
number in [0, 1] (sigmoid already applied). Its model card states no training data, no
metrics and no camera type, so its score is UNVALIDATED until it is measured on real
footage: it is only ever combined with the collision-motion evidence, never trusted alone.
"""

import threading
from pathlib import Path

import cv2
import numpy as np

N_FRAMES = 16
SIZE = 112


class ClassifierError(RuntimeError):
    """Loading or running the classifier failed. Message is safe to show the user."""


class AccidentClassifier:
    def __init__(self, weights_path: Path, device: str = "cpu") -> None:
        self.weights_path = Path(weights_path)
        self.name = self.weights_path.name
        self.device = device
        if not self.weights_path.is_file():
            raise ClassifierError(
                f"Classifier weights not found at {self.weights_path}. "
                "Download crash_detector_3dresnet_jit.pt (133 MB) into the models folder.")
        try:
            import torch

            self._torch = torch
            self._model = torch.jit.load(str(self.weights_path), map_location=device).eval()
        except Exception as exc:
            raise ClassifierError(f"Could not load classifier: {type(exc).__name__}: {exc}") from exc
        self._lock = threading.Lock()

    def read_window(self, video_path: Path, t_start: float, t_end: float) -> np.ndarray:
        """16 frames spread evenly over [t_start, t_end], as float32 (16, 112, 112, 3) RGB 0-1.

        Only the window is decoded (seek, then sequential grab); the video is never loaded whole.
        """
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise ClassifierError("The video file could not be opened.")
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps <= 0 or total <= 0:
                raise ClassifierError("The video reports no frame rate or no frames.")
            first = max(0, int(t_start * fps))
            last = min(total - 1, max(first, int(t_end * fps)))
            wanted = np.linspace(first, last, N_FRAMES).round().astype(int)
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            frames, index, w = [], first, 0
            while w < N_FRAMES and index <= last:
                if not cap.grab():
                    break
                if index == wanted[w]:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    small = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                    frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                    w += 1
                    while w < N_FRAMES and wanted[w] == index:  # short window: repeat frame
                        frames.append(frames[-1])
                        w += 1
                index += 1
            if not frames:
                raise ClassifierError("No frames could be read for this window.")
            while len(frames) < N_FRAMES:  # video ended early: pad with the last frame
                frames.append(frames[-1])
            return np.stack(frames).astype(np.float32) / 255.0
        finally:
            cap.release()

    def score_clip(self, clip: np.ndarray) -> float:
        """clip: (16, 112, 112, 3) float32 RGB 0-1 -> score in [0, 1]."""
        try:
            torch = self._torch
            x = torch.from_numpy(clip).permute(3, 0, 1, 2).unsqueeze(0).contiguous()  # 1,3,16,H,W
            with self._lock, torch.no_grad():
                return float(self._model(x.to(self.device)).flatten()[0])
        except Exception as exc:
            raise ClassifierError(f"Classifier inference failed: {type(exc).__name__}: {exc}") from exc

    def score_window(self, video_path: Path, t_start: float, t_end: float) -> float:
        return self.score_clip(self.read_window(video_path, t_start, t_end))
