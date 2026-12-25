"""Unit tests for the SAMURAI-mode Kalman filter mask selection.

Run from the `sam2` directory:
    pytest tests/test_samurai_mode.py
"""

import numpy as np
import pytest
import torch

from sam2.modeling.sam2_base import SAM2Base


class _DummySamurai(SAM2Base):
    """Minimal SAM2Base instance exposing only the Kalman filter state and helpers."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.samurai_mode = True
        self.stable_frames_threshold = 2
        self.stable_ious_threshold = 0.3
        self.kf_score_weight = 0.25
        self.memory_bank_iou_threshold = 0.5
        self.memory_bank_obj_score_threshold = 0.0
        self.memory_bank_kf_score_threshold = 0.0
        from sam2.utils.kalman_filter import KalmanFilter

        self.kf = KalmanFilter()
        self._reset_kf_state()


def _mask(box, size=64):
    """A mask whose positive pixels (logit > 0) cover `box` = (x1, y1, x2, y2)."""
    m = torch.full((size, size), -1.0)
    x1, y1, x2, y2 = box
    m[y1:y2, x1:x2] = 1.0
    return m


def _multimasks(boxes):
    """[B, M, H, W] masks from a list of per-batch lists of boxes."""
    return torch.stack(
        [torch.stack([_mask(b) for b in row]) for row in boxes], dim=0
    )


def test_single_object_matches_argmax_and_initiates_kf():
    model = _DummySamurai()
    ious = torch.tensor([[0.4, 0.9, 0.2]])
    masks = _multimasks([[(4, 4, 20, 20), (0, 0, 16, 16), (8, 8, 30, 30)]])
    best, kf_ious = model._select_samurai_masks(ious, masks, [0])
    assert best.tolist() == [1]
    assert kf_ious is None
    assert model.stable_frames == [1]
    assert model.frame_cnt == 1
    # Kalman filter was initiated from the bbox of the selected mask
    assert model.kf_mean[0] is not None
    assert model.kf_covariance[0] is not None


def test_two_objects_run_and_keep_independent_kf_states():
    """B=2 used to crash with `Boolean value of Tensor with more than one value is ambiguous`."""
    model = _DummySamurai()
    # object 0: box near top-left; object 1: box near bottom-right
    masks = _multimasks(
        [
            [(2, 2, 18, 18), (0, 0, 10, 10), (4, 4, 22, 22)],
            [(40, 40, 60, 60), (38, 38, 58, 58), (42, 42, 62, 62)],
        ]
    )
    ious = torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.1, 0.9]])

    # frame 1: both initiate
    best, kf_ious = model._select_samurai_masks(ious, masks, [0, 1])
    assert best.tolist() == [0, 2]
    assert model.stable_frames == [1, 1]
    center0 = model.kf_mean[0][:2].copy()
    center1 = model.kf_mean[1][:2].copy()
    assert center0[0] < center1[0] and center0[1] < center1[1]

    # frame 2: both still below threshold -> predict + update
    best, kf_ious = model._select_samurai_masks(ious, masks, [0, 1])
    assert best.tolist() == [0, 2]
    assert model.stable_frames == [2, 2]
    assert model.frame_cnt == 2


def test_motion_weighted_stage_reports_kf_ious_for_each_object():
    model = _DummySamurai()
    model.stable_frames_threshold = 1
    masks = _multimasks(
        [
            [(2, 2, 18, 18), (20, 20, 36, 36), (0, 0, 8, 8)],
            [(40, 40, 60, 60), (20, 20, 40, 40), (44, 44, 64, 64)],
        ]
    )
    ious = torch.tensor([[0.6, 0.6, 0.2], [0.6, 0.6, 0.9]])

    model._select_samurai_masks(ious, masks, [0, 1])  # initiate
    assert model.stable_frames == [1, 1]
    best, kf_ious = model._select_samurai_masks(ious, masks, [0, 1])  # weighted stage
    assert kf_ious is not None and kf_ious.shape == (2,)
    # Selected mask of object 0 must overlap its own Kalman prediction, not object 1's.
    assert best[0].item() == 0
    assert best[1].item() == 2


def test_batch_row_uses_its_object_slot():
    """A batch of 2 rows mapped to object slots [1, 0] must use each object's own KF state."""
    model = _DummySamurai()
    model.stable_frames_threshold = 1
    masks = _multimasks(
        [
            [(40, 40, 60, 60), (0, 0, 10, 10), (44, 44, 64, 64)],  # row for object slot 1
            [(2, 2, 18, 18), (20, 20, 36, 36), (0, 0, 8, 8)],  # row for object slot 0
        ]
    )
    # Initialise slot 0 from object-0 mask and slot 1 from object-1 mask
    ious_init = torch.tensor([[0.9, 0.1, 0.1], [0.9, 0.1, 0.1]])
    model._select_samurai_masks(ious_init, masks, [1, 0])
    slot0_before = model.kf_mean[0][:2].copy()
    slot1_before = model.kf_mean[1][:2].copy()
    assert slot0_before[0] < slot1_before[0]

    ious = torch.tensor([[0.6, 0.6, 0.9], [0.6, 0.6, 0.2]])
    best, kf_ious = model._select_samurai_masks(ious, masks, [1, 0])
    assert best.tolist() == [2, 0]
    assert kf_ious is not None
    # slot 0 is still the top-left track and slot 1 the bottom-right track
    assert model.kf_mean[0][0] < model.kf_mean[1][0]


def test_memory_bank_filter_accepts_single_and_batched_scores():
    model = _DummySamurai()
    # single object: same result as the scalar comparison
    assert model._is_valid_memory_frame(
        torch.tensor([0.9]), torch.tensor([[1.0]]), None
    )
    assert not model._is_valid_memory_frame(
        torch.tensor([0.4]), torch.tensor([[1.0]]), torch.tensor([0.9])
    )
    # batched: frame is kept only if every object passes
    assert model._is_valid_memory_frame(
        torch.tensor([0.9, 0.8]), torch.tensor([[1.0], [2.0]]), torch.tensor([0.5, 0.5])
    )
    assert not model._is_valid_memory_frame(
        torch.tensor([0.9, 0.4]), torch.tensor([[1.0], [2.0]]), torch.tensor([0.5, 0.5])
    )
    assert not model._is_valid_memory_frame(
        torch.tensor([0.9, 0.8]), torch.tensor([[-1.0], [2.0]]), None
    )


def test_reset_and_remap_kf_state():
    model = _DummySamurai()
    model._ensure_kf_state(2)
    model.kf_mean[0] = np.zeros(8)
    model.kf_mean[2] = np.ones(8)
    model.stable_frames[2] = 5
    model.frame_cnt = 7
    model._remap_kf_state({0: 0, 2: 1})
    assert len(model.kf_mean) == 2
    assert model.kf_mean[0] is not None and model.kf_mean[1] is not None
    assert model.stable_frames == [0, 5]
    model._reset_kf_state()
    assert model.kf_mean is None and model.kf_covariance is None
    assert model.stable_frames is None and model.frame_cnt == 0


def _reference_b1_selection(model, ious, masks, frame_idx):
    """Upstream (B=1) SAMURAI selection logic, for equivalence testing."""
    kf_mean, kf_cov = model._ref_mean, model._ref_cov
    stable = model._ref_stable
    obj_ious = ious[0]
    kf_ious = None
    if (kf_mean is None and kf_cov is None) or stable == 0:
        best = int(torch.argmax(obj_ious))
        bbox = model._mask_to_bbox(masks[0, best])
        kf_mean, kf_cov = model.kf.initiate(model.kf.xyxy_to_xyah(bbox))
        stable += 1
    elif stable < model.stable_frames_threshold:
        kf_mean, kf_cov = model.kf.predict(kf_mean, kf_cov)
        best = int(torch.argmax(obj_ious))
        bbox = model._mask_to_bbox(masks[0, best])
        if obj_ious[best] > model.stable_ious_threshold:
            kf_mean, kf_cov = model.kf.update(
                kf_mean, kf_cov, model.kf.xyxy_to_xyah(bbox)
            )
            stable += 1
        else:
            stable = 0
    else:
        kf_mean, kf_cov = model.kf.predict(kf_mean, kf_cov)
        boxes = [model._mask_to_bbox(masks[0, i]) for i in range(ious.shape[1])]
        kf_row = torch.tensor(model.kf.compute_iou(kf_mean[:4], boxes))
        weighted = model.kf_score_weight * kf_row + (
            1 - model.kf_score_weight
        ) * obj_ious
        best = int(torch.argmax(weighted))
        kf_ious = kf_row[best]
        if obj_ious[best] < model.stable_ious_threshold:
            stable = 0
        else:
            kf_mean, kf_cov = model.kf.update(
                kf_mean, kf_cov, model.kf.xyxy_to_xyah(boxes[best])
            )
    model._ref_mean, model._ref_cov, model._ref_stable = kf_mean, kf_cov, stable
    return best, kf_ious


def test_single_object_matches_reference_over_six_frames():
    """B=1: selected mask, KF state and stable_frames match the upstream logic exactly."""
    model = _DummySamurai()
    model.stable_frames_threshold = 2
    model._ref_mean, model._ref_cov, model._ref_stable = None, None, 0

    boxes = [(2, 2, 18, 18), (6, 6, 22, 22), (10, 10, 26, 26), (20, 20, 36, 36), (0, 0, 8, 8)]
    # 6 frames: two low-IoU frames force the stable_frames reset and re-initiation
    ious_seq = [
        torch.tensor([[0.9, 0.2, 0.1]]),
        torch.tensor([[0.4, 0.8, 0.1]]),
        torch.tensor([[0.1, 0.2, 0.9]]),
        torch.tensor([[0.2, 0.1, 0.9]]),
        torch.tensor([[0.8, 0.6, 0.1]]),
        torch.tensor([[0.1, 0.8, 0.2]]),
    ]
    for t, ious in enumerate(ious_seq):
        masks = _multimasks([boxes])
        ref_best, ref_kf = _reference_b1_selection(model, ious, masks, t)
        best, kf_ious = model._select_samurai_masks(ious, masks, [0])
        assert best.tolist() == [ref_best], t
        assert (kf_ious is None) == (ref_kf is None), t
        if ref_kf is not None:
            assert torch.allclose(
                kf_ious.cpu().double(), ref_kf.reshape(1).double(), atol=1e-6
            ), t
        assert model.stable_frames[0] == model._ref_stable, t
        assert np.array_equal(model.kf_mean[0], model._ref_mean), t
        assert np.array_equal(model.kf_covariance[0], model._ref_cov), t
    assert model.frame_cnt == len(ious_seq)
