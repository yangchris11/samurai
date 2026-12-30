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
    assert model._is_valid_memory_frame(
        torch.tensor([0.9]), torch.tensor([[1.0]]), None
    ).tolist() == [True]
    assert model._is_valid_memory_frame(
        torch.tensor([0.4]), torch.tensor([[1.0]]), torch.tensor([0.9])
    ).tolist() == [False]
    assert model._is_valid_memory_frame(
        torch.tensor([0.9, 0.8]), torch.tensor([[1.0], [2.0]]), torch.tensor([0.5, 0.5])
    ).tolist() == [True, True]
    assert model._is_valid_memory_frame(
        torch.tensor([0.9, 0.4]), torch.tensor([[1.0], [2.0]]), torch.tensor([0.5, 0.5])
    ).tolist() == [True, False]
    assert model._is_valid_memory_frame(
        torch.tensor([0.9, 0.8]), torch.tensor([[-1.0], [2.0]]), None
    ).tolist() == [False, True]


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
class _RecordingMemoryAttention(torch.nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.calls = []

    def forward(self, curr, curr_pos, memory, memory_pos, num_obj_ptr_tokens=0):
        self.calls.append((memory.clone(), memory_pos.clone(), num_obj_ptr_tokens))
        # Return a deterministic summary of memory per batch element: [HW, B, C]
        curr_t = curr[0] if isinstance(curr, list) else curr
        mem_mean = memory.mean(dim=0, keepdim=True)  # [1, B, mem_dim]
        pad = torch.zeros(
            curr_t.size(0),
            curr_t.size(1),
            curr_t.size(2) - mem_mean.size(2),
            device=curr_t.device,
            dtype=curr_t.dtype,
        )
        return torch.cat([mem_mean.expand(curr_t.size(0), -1, -1), pad], dim=-1)


def _make_memory_dummy(num_maskmem=5, max_obj_ptrs=8, hidden_dim=8, mem_dim=4):
    model = _DummySamurai()
    model.hidden_dim = hidden_dim
    model.mem_dim = mem_dim
    model.num_maskmem = num_maskmem
    model.max_cond_frames_in_attn = -1
    model.max_obj_ptrs_in_encoder = max_obj_ptrs
    model.memory_temporal_stride_for_eval = 1
    model.use_obj_ptrs_in_encoder = False
    model.directly_add_no_mem_embed = True
    model.maskmem_tpos_enc = torch.zeros(num_maskmem, 1, 1, mem_dim)
    model.memory_attention = _RecordingMemoryAttention(hidden_dim)
    return model


def _mem_out(frame_tag, iou_scores, obj_scores, kf_scores=None, mem_dim=4, h=2, w=2):
    B = len(iou_scores)
    feats = torch.zeros(B, mem_dim, h, w)
    for b in range(B):
        feats[b] = float(frame_tag * 10 + b)
    pos = [torch.full((B, mem_dim, h, w), float(frame_tag))]
    return {
        "maskmem_features": feats,
        "maskmem_pos_enc": pos,
        "best_iou_score": torch.tensor(iou_scores, dtype=torch.float32),
        "object_score_logits": torch.tensor([[s] for s in obj_scores], dtype=torch.float32),
        "kf_score": None if kf_scores is None else torch.tensor(kf_scores, dtype=torch.float32),
    }


def test_per_object_memory_selection_same_count_different_frames():
    model = _make_memory_dummy(num_maskmem=4, max_obj_ptrs=8)
    output_dict = {
        "cond_frame_outputs": {0: _mem_out(0, [1.0, 1.0], [10.0, 10.0])},
        "non_cond_frame_outputs": {
            2: _mem_out(2, [0.9, 0.9], [5.0, 5.0]),
            3: _mem_out(3, [0.9, 0.9], [5.0, 5.0]),
            4: _mem_out(4, [0.9, 0.1], [5.0, -5.0]),  # obj 1 occluded on frame 4
            5: _mem_out(5, [0.9, 0.9], [5.0, 5.0]),
            6: _mem_out(6, [0.9, 0.9], [5.0, 5.0]),
        },
    }
    curr = [torch.zeros(4, 2, model.hidden_dim)]
    curr_pos = [torch.zeros(4, 2, model.hidden_dim)]
    model._prepare_memory_conditioned_features(
        frame_idx=7,
        is_init_cond_frame=False,
        current_vision_feats=curr,
        current_vision_pos_embeds=curr_pos,
        feat_sizes=[(2, 2)],
        output_dict=output_dict,
        num_frames=10,
    )
    # Same number of selected frames (3 each) -> single batched memory_attention call
    assert len(model.memory_attention.calls) == 1
    mem, _, _ = model.memory_attention.calls[0]
    # 1 cond frame + 3 non-cond frames = 4 frames * (2*2) tokens = 16 tokens
    assert mem.shape == (16, 2, model.mem_dim)
    # obj 0 selected frames [0, 4, 5, 6]; obj 1 selected frames [0, 3, 5, 6]
    obj0_tags = [int(mem[k * 4, 0, 0].item()) for k in range(4)]
    obj1_tags = [int(mem[k * 4, 1, 0].item()) for k in range(4)]
    assert obj0_tags == [0, 40, 50, 60]
    assert obj1_tags == [1, 31, 51, 61]


def test_per_object_memory_selection_occluded_object_does_not_drop_other_memories():
    model = _make_memory_dummy(num_maskmem=5, max_obj_ptrs=8)
    output_dict = {
        "cond_frame_outputs": {0: _mem_out(0, [1.0, 1.0], [10.0, 10.0])},
        "non_cond_frame_outputs": {
            2: _mem_out(2, [0.9, 0.1], [5.0, -5.0]),  # obj 1 occluded
            3: _mem_out(3, [0.9, 0.1], [5.0, -5.0]),  # obj 1 occluded
            4: _mem_out(4, [0.9, 0.1], [5.0, -5.0]),  # obj 1 occluded
            5: _mem_out(5, [0.9, 0.1], [5.0, -5.0]),  # obj 1 occluded (still kept as prev frame)
        },
    }
    curr = [torch.zeros(4, 2, model.hidden_dim)]
    curr_pos = [torch.zeros(4, 2, model.hidden_dim)]
    out_batched = model._prepare_memory_conditioned_features(
        frame_idx=6,
        is_init_cond_frame=False,
        current_vision_feats=curr,
        current_vision_pos_embeds=curr_pos,
        feat_sizes=[(2, 2)],
        output_dict=output_dict,
        num_frames=10,
    )
    # Mixed frame counts -> per-object memory_attention calls (1 per object)
    assert len(model.memory_attention.calls) == 2
    mem0, _, _ = model.memory_attention.calls[0]
    mem1, _, _ = model.memory_attention.calls[1]
    # obj 0 keeps cond + all 4 valid frames [0, 2, 3, 4, 5] -> 20 tokens
    assert mem0.shape == (20, 1, model.mem_dim)
    assert [int(mem0[k * 4, 0, 0].item()) for k in range(5)] == [0, 20, 30, 40, 50]
    # obj 1 has cond + prev frame [0, 5] -> 8 tokens (prev frame rule preserved)
    assert mem1.shape == (8, 1, model.mem_dim)
    assert [int(mem1[k * 4, 0, 0].item()) for k in range(2)] == [1, 51]

    # Verify each object output matches running that object alone (B=1)
    for b in range(2):
        single_out_dict = {
            k: {
                f: {
                    "maskmem_features": v["maskmem_features"][b : b + 1],
                    "maskmem_pos_enc": [x[b : b + 1] for x in v["maskmem_pos_enc"]],
                    "best_iou_score": v["best_iou_score"][b : b + 1],
                    "object_score_logits": v["object_score_logits"][b : b + 1],
                    "kf_score": None,
                }
                for f, v in d.items()
            }
            for k, d in output_dict.items()
        }
        single_model = _make_memory_dummy(num_maskmem=5, max_obj_ptrs=8)
        out_single = single_model._prepare_memory_conditioned_features(
            frame_idx=6,
            is_init_cond_frame=False,
            current_vision_feats=[curr[0][:, b : b + 1]],
            current_vision_pos_embeds=[curr_pos[0][:, b : b + 1]],
            feat_sizes=[(2, 2)],
            output_dict=single_out_dict,
            num_frames=10,
        )
        assert torch.allclose(out_batched[b : b + 1], out_single)


def _make_mock_predictor(image_size=64, num_frames=8):
    from collections import OrderedDict
    from sam2.sam2_video_predictor import SAM2VideoPredictor
    from sam2.utils.kalman_filter import KalmanFilter

    class _MockPredictor(SAM2VideoPredictor):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.samurai_mode = True
            self.image_size = image_size
            self.hidden_dim = 8
            self.mem_dim = 4
            self.num_maskmem = 4
            self.stable_frames_threshold = 2
            self.stable_ious_threshold = 0.3
            self.kf_score_weight = 0.25
            self.memory_bank_iou_threshold = 0.5
            self.memory_bank_obj_score_threshold = 0.0
            self.memory_bank_kf_score_threshold = 0.0
            self.add_all_frames_to_correct_as_cond = True
            self.clear_non_cond_mem_around_input = False
            self.clear_non_cond_mem_for_multi_obj = False
            self.non_overlap_masks = False
            self.non_overlap_masks_for_mem_enc = False
            self.fill_hole_area = 0
            self.kf = KalmanFilter()
            self._reset_kf_state()
            self.boxes_by_frame_and_obj = {}

        def _get_image_feature(self, inference_state, frame_idx, batch_size):
            return (None, None, [torch.zeros(4, batch_size, self.hidden_dim)], [torch.zeros(4, batch_size, self.hidden_dim)], [(2, 2)])

        def _run_memory_encoder(self, inference_state, frame_idx, batch_size, high_res_masks, object_score_logits, is_mask_from_pts):
            return torch.zeros(batch_size, self.mem_dim, 2, 2), [torch.zeros(batch_size, self.mem_dim, 2, 2)]

        def _get_maskmem_pos_enc(self, inference_state, current_out):
            return current_out["maskmem_pos_enc"]

        def _run_single_frame_inference(
            self, inference_state, output_dict, frame_idx, batch_size,
            is_init_cond_frame, point_inputs, mask_inputs, reverse=False,
            run_mem_encoder=True, prev_sam_mask_logits=None, kf_obj_inds=None,
        ):
            inds = list(range(batch_size)) if kf_obj_inds is None else kf_obj_inds
            low_res = self.image_size // 4
            if mask_inputs is not None:
                high_res_masks = mask_inputs.float() * 20.0 - 10.0
                low_res_masks = torch.nn.functional.interpolate(
                    high_res_masks, size=(low_res, low_res), mode="bilinear", align_corners=False
                )
                best_iou = torch.ones(batch_size)
                kf_score = torch.ones(batch_size)
            else:
                # Build 3 candidate masks per object and run real _select_samurai_masks
                cand_boxes = []
                for obj_idx in inds:
                    box = self.boxes_by_frame_and_obj[(frame_idx, obj_idx)]
                    cand_boxes.append([box, (0, 0, 4, 4), (0, 0, 4, 4)])
                multimasks = torch.stack(
                    [torch.stack([_mask(b, size=self.image_size) for b in row]) for row in cand_boxes], dim=0
                )
                ious = torch.tensor([[0.9, 0.1, 0.1]] * batch_size)
                best_inds, kf_score = self._select_samurai_masks(ious, multimasks, inds)
                high_res_masks = multimasks[torch.arange(batch_size), best_inds].unsqueeze(1)
                low_res_masks = torch.nn.functional.interpolate(
                    high_res_masks, size=(low_res, low_res), mode="bilinear", align_corners=False
                )
                best_iou = ious[torch.arange(batch_size), best_inds]
            out = {
                "maskmem_features": torch.zeros(batch_size, self.mem_dim, 2, 2) if run_mem_encoder else None,
                "maskmem_pos_enc": [torch.zeros(batch_size, self.mem_dim, 2, 2)] if run_mem_encoder else None,
                "pred_masks": low_res_masks,
                "obj_ptr": torch.zeros(batch_size, self.hidden_dim),
                "object_score_logits": torch.full((batch_size, 1), 10.0),
                "best_iou_score": best_iou,
                "kf_score": kf_score,
            }
            return out, low_res_masks

    pred = _MockPredictor()
    state = {
        "num_frames": num_frames,
        "offload_state_to_cpu": False,
        "video_height": image_size,
        "video_width": image_size,
        "device": torch.device("cpu"),
        "storage_device": torch.device("cpu"),
        "point_inputs_per_obj": {},
        "mask_inputs_per_obj": {},
        "cached_features": {},
        "constants": {},
        "obj_id_to_idx": OrderedDict(),
        "obj_idx_to_id": OrderedDict(),
        "obj_ids": [],
        "output_dict": {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}},
        "output_dict_per_obj": {},
        "temp_output_dict_per_obj": {},
        "consolidated_frame_inds": {"cond_frame_outputs": set(), "non_cond_frame_outputs": set()},
        "tracking_has_started": False,
        "frames_already_tracked": {},
        "kf_reinit_objs_per_frame": {},
    }
    return pred, state


def test_correction_on_earlier_frame_reinitializes_only_corrected_object_kf():
    pred, state = _make_mock_predictor(image_size=64, num_frames=7)
    # Object 0 moves near top-left; object 1 stays near bottom-right
    for f in range(7):
        pred.boxes_by_frame_and_obj[(f, 0)] = (2 + 2 * f, 2 + 2 * f, 18 + 2 * f, 18 + 2 * f)
        pred.boxes_by_frame_and_obj[(f, 1)] = (40, 40, 56, 56)

    pred.add_new_points_or_box(state, frame_idx=0, obj_id=1, points=[[10, 10]], labels=[1])
    pred.add_new_points_or_box(state, frame_idx=0, obj_id=2, points=[[48, 48]], labels=[1])
    list(pred.propagate_in_video(state))
    assert pred.stable_frames == [2, 2]
    assert pred.kf_mean[0][0] > 18.0  # at frame 6 position (~22)
    obj1_mean_before = pred.kf_mean[1].copy()
    obj1_cov_before = pred.kf_covariance[1].copy()
    obj1_stable_before = pred.stable_frames[1]

    # Correct only object 0 on earlier frame 2 with a shifted mask
    corrected_box = (24, 4, 40, 20)
    pred.boxes_by_frame_and_obj[(2, 0)] = corrected_box
    pred.add_new_points_or_box(state, frame_idx=2, obj_id=1, points=[[32, 12]], labels=[1])

    # Re-propagate passing frame 2 (stop right after frame 2)
    list(pred.propagate_in_video(state, start_frame_idx=2, max_frame_num_to_track=0))
    assert pred.stable_frames[0] == 1
    expected_xyah = pred.kf.xyxy_to_xyah(
        pred._mask_to_bbox(
            torch.nn.functional.interpolate(
                state["output_dict"]["cond_frame_outputs"][2]["pred_masks"][0:1],
                size=(pred.image_size, pred.image_size),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
        )
    )
    assert np.allclose(pred.kf_mean[0][:4], expected_xyah, atol=1e-5)
    assert np.allclose(pred.kf_mean[0][4:], 0.0, atol=1e-6)
    # Object 1 KF state must remain untouched
    assert pred.stable_frames[1] == obj1_stable_before
    assert np.array_equal(pred.kf_mean[1], obj1_mean_before)
    assert np.array_equal(pred.kf_covariance[1], obj1_cov_before)

    # Also verify add_new_mask correction on earlier frame 3
    mask_box = (4, 32, 20, 48)
    corr_mask = (_mask(mask_box, size=64) > 0)
    pred.add_new_mask(state, frame_idx=3, obj_id=1, mask=corr_mask)
    list(pred.propagate_in_video(state, start_frame_idx=3, max_frame_num_to_track=0))
    assert pred.stable_frames[0] == 1
    assert pred.kf_mean[0][1] > 35.0  # y-center moved to ~40
    assert pred.stable_frames[1] == obj1_stable_before
    assert np.array_equal(pred.kf_mean[1], obj1_mean_before)
