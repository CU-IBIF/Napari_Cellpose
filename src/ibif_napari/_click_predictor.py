"""The network behind the Click to segment tab: Segment Anything 2 (Ravi et al. 2024; package
`sam2`, Apache-2.0), fed the way micro-sam 2 (Archit et al. 2026, MIT) feeds it, whose weights it
runs. Imported only in the tab's own process, and only when `sam2` is installed.

What is taken over from micro-sam: an image is resized so that its longer side is 1024 pixels and
padded, never stretched; a click gives one mask in an image; and a Z stack is followed plane by
plane like a video, from planes that were clicked on, first down and then up.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from sam2 import sam2_video_predictor
from sam2.sam2_video_predictor import SAM2VideoPredictor

sam2_video_predictor.tqdm = lambda planes, **_: planes  # no progress bars in the terminal

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # what SAM 2 was trained with
OBJECT = 1


def build(config, state, device):
    """The network of a SAM 2 configuration, with its weights."""
    from hydra import compose
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    import sam2  # noqa: F401  (tells hydra where the configurations are)

    cfg = compose(config_name=config, overrides=[f"++model._target_={__name__}.ClickPredictor"])
    OmegaConf.resolve(cfg)
    net = instantiate(cfg.model, _recursive_=True)
    net.load_state_dict(state)
    return net.to(device).eval()


def fitted(shape, size):
    """(height, width) of an image of `shape` when its longer side is `size`."""
    scale = size / max(shape)
    return tuple(max(1, int(n * scale + 0.5)) for n in shape)


class ClickPredictor(SAM2VideoPredictor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # A click on a plane that was already followed corrects it for the planes around it.
        self.add_all_frames_to_correct_as_cond = True
        self.clear_non_cond_mem_around_input = True
        self._position = None  # the encoding of the pixels' positions, the same for every image

    def _half(self):
        """bfloat16 on NVIDIA GPUs that have it, as SAM 2 is meant to run there."""
        on = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=on)

    # ---- one image ---------------------------------------------------------------------------

    @torch.inference_mode()
    def encode(self, image):
        """The features of an image (Y, X) with values 0-1: the slow part, once per image. They are
        kept in half precision in the computer's memory (8 MB)."""
        x = torch.from_numpy(np.ascontiguousarray(image, np.float32)).to(self.device)[None, None].expand(1, 3, -1, -1)
        h, w = fitted(image.shape, self.image_size)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        x = F.pad(x, (0, self.image_size - w, 0, self.image_size - h))
        mean, std = (torch.tensor(v, device=self.device)[None, :, None, None] for v in (MEAN, STD))
        with self._half():
            out = self.forward_image((x - mean) / std)
        if self._position is None:
            self._position = [p.float() for p in out["vision_pos_enc"]]
        return [f.to("cpu", torch.float16) for f in out["backbone_fpn"]]

    def _features(self, stored):
        maps = [f.to(self.device, torch.float32) for f in stored]
        return self._prepare_backbone_features({"backbone_fpn": maps, "vision_pos_enc": list(self._position)})

    @torch.inference_mode()
    def decode(self, stored, points, labels, shape):
        """The object at `points` (N, 2: x, y in the image's pixels; `labels` 1 on it, 0 not on it):
        (scores (Y, X), above 0 inside it; the network's own estimate of the IoU)."""
        _, vision, _, sizes = self._features(stored)
        if self.directly_add_no_mem_embed:
            vision[-1] = vision[-1] + self.no_mem_embed
        maps = [v.permute(1, 2, 0).view(1, -1, *s) for v, s in zip(vision, sizes)]
        coords = self._scaled(points, shape)[None]
        given = torch.as_tensor(np.asarray(labels), dtype=torch.int32, device=self.device)[None]
        with self._half():
            sparse, dense = self.sam_prompt_encoder(points=(coords, given), boxes=None, masks=None)
            low, iou, _, _ = self.sam_mask_decoder(
                image_embeddings=maps[-1], image_pe=self.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=False,
                repeat_image=False, high_res_features=maps[:-1])
        return self._to_image(low.float(), shape), float(iou.float().max())

    def _scaled(self, points, shape):
        points = torch.as_tensor(np.asarray(points, np.float32), device=self.device)
        h, w = fitted(shape, self.image_size)
        return points * torch.tensor([w / shape[1], h / shape[0]], device=self.device)

    def _to_image(self, low, shape):
        """The network's small square mask on the image's pixels."""
        h, w = fitted(shape, self.image_size)
        full = F.interpolate(low, (self.image_size,) * 2, mode="bilinear", align_corners=False)[..., :h, :w]
        return F.interpolate(full, tuple(shape), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

    # ---- a Z stack ---------------------------------------------------------------------------

    def follow(self, planes, shape, prompts, patience=2):
        """Follow the object clicked on through a stack: yields (z, scores (Y, X)) for every plane
        it is looked for on, some of them twice (the later one counts).

        `planes`: a function giving the features (`encode`) of plane z, and how many there are;
        `prompts`: {z: (points (N, 2: x, y), labels)}. It stops `patience` planes after the object
        was last seen, beyond the planes clicked on."""
        fetch, count = planes
        state = {"planes": fetch, "num_frames": count, "video_height": max(shape), "video_width": max(shape),
                 "device": self.device, "storage_device": self.device, "offload_state_to_cpu": False,
                 "offload_video_to_cpu": True, "cached_features": {}, "constants": {}, "point_inputs_per_obj": {},
                 "mask_inputs_per_obj": {}, "obj_id_to_idx": OrderedDict(), "obj_idx_to_id": OrderedDict(),
                 "obj_ids": [], "output_dict_per_obj": {}, "temp_output_dict_per_obj": {},
                 "frames_tracked_per_obj": {}}
        on = {z: p for z, p in prompts.items() if 1 in list(p[1])}
        off = {z: p for z, p in prompts.items() if z not in on}
        if not on:
            raise ValueError("click on the object in at least one plane")
        self._click(state, on, shape)
        yield from self._both_ways(state, shape, on, patience)
        # Clicks that only say "not here" mean nothing before the object has reached that plane.
        tracked = state["frames_tracked_per_obj"][0]
        off = {z: p for z, p in off.items() if z in tracked}
        if off:
            self._click(state, off, shape)
            yield from self._both_ways(state, shape, prompts, patience)

    def _click(self, state, prompts, shape):
        side = max(shape)
        for z, (points, labels) in sorted(prompts.items()):
            points = self._scaled(points, shape).cpu() * (side / self.image_size)  # it divides by the side again
            # One by one, each correcting what the ones before gave, as the network was trained;
            # the first is one on the object, when there is one.
            order = sorted(range(len(labels)), key=lambda i: i != (list(labels).index(1) if 1 in labels else 0))
            for i in order:
                with self._half():
                    self.add_new_points_or_box(state, z, OBJECT, points=points[i:i + 1],
                                               labels=torch.tensor([int(labels[i])], dtype=torch.int32),
                                               clear_old_points=False)

    def _both_ways(self, state, shape, prompts, patience):
        first, last = min(prompts), max(prompts)
        for reverse in (False, True):
            gone = 0
            for z, _, square in self.propagate_in_video(state, reverse=reverse):
                scores = self._crop(square, shape)
                yield z, scores
                gone = 0 if (scores > 0).any() else gone + 1
                if gone >= patience and (z < first if reverse else z > last):
                    break

    def _crop(self, square, shape):
        """The predictor's square masks have the image in their top left corner."""
        return square[0, 0, :shape[0], :shape[1]].float().cpu().numpy()

    # ---- what the predictor asks for ------------------------------------------------------------

    def _get_image_feature(self, inference_state, frame_idx, batch_size):
        cache = inference_state["cached_features"]
        if frame_idx not in cache:
            cache.clear()
            cache[frame_idx] = inference_state["planes"](frame_idx)
        return (None, *self._features(cache[frame_idx]))  # one object at a time

    def _clear_obj_non_cond_mem_around_input(self, inference_state, frame_idx, obj_idx):
        """Forget the followed planes near one that was clicked on: they may show what the click corrects.
        (`sam2` 1.1.0 calls this method but does not have it.)"""
        near = self.memory_temporal_stride_for_eval * self.num_maskmem
        followed = inference_state["output_dict_per_obj"][obj_idx]["non_cond_frame_outputs"]
        for z in range(frame_idx - near, frame_idx + near + 1):
            followed.pop(z, None)

    def _run_single_frame_inference(self, *args, **kwargs):
        with self._half():
            out, masks = super()._run_single_frame_inference(*args, **kwargs)
        out["maskmem_features"] = self._memory(out["maskmem_features"])
        return out, masks

    def _run_memory_encoder(self, *args, **kwargs):
        with self._half():
            memory, position = super()._run_memory_encoder(*args, **kwargs)
        return self._memory(memory), position

    def _memory(self, memory):
        """SAM 2 keeps its memory in bfloat16, which only fits when the rest runs in it too."""
        halves = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        return memory if memory is None or halves else memory.float()


__all__ = ["ClickPredictor", "build", "fitted"]
