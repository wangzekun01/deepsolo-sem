from typing import List
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from detectron2.modeling.meta_arch.build import META_ARCH_REGISTRY
from detectron2.modeling import build_backbone
from detectron2.structures import ImageList, Instances
from adet.layers.pos_encoding import PositionalEncoding2D
from adet.modeling.model.losses import SetCriterion
from adet.modeling.model.matcher import build_matcher
from adet.modeling.model.detection_transformer import DETECTION_TRANSFORMER
from adet.utils.misc import NestedTensor


class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)

    def forward(self, tensor_list: NestedTensor):
        xs = self[0](tensor_list)
        out: List[NestedTensor] = []
        pos = []
        for _, x in xs.items():
            out.append(x)
            # position encoding
            pos.append(self[1](x).to(x.tensors.dtype))

        return out, pos


class MaskedBackbone(nn.Module):
    """ This is a thin wrapper around D2's backbone to provide padding masking"""
    def __init__(self, cfg):
        super().__init__()
        self.backbone = build_backbone(cfg)
        backbone_shape = self.backbone.output_shape()
        self.feature_strides = [backbone_shape[f].stride for f in backbone_shape.keys()]
        self.num_channels = backbone_shape[list(backbone_shape.keys())[-1]].channels

    def forward(self, images):
        features = self.backbone(images.tensor)
        masks = self.mask_out_padding(
            [features_per_level.shape for features_per_level in features.values()],
            images.image_sizes,
            images.tensor.device,
        )
        assert len(features) == len(masks)
        for i, k in enumerate(features.keys()):
            features[k] = NestedTensor(features[k], masks[i])
        return features

    def mask_out_padding(self, feature_shapes, image_sizes, device):
        masks = []
        assert len(feature_shapes) == len(self.feature_strides)
        for idx, shape in enumerate(feature_shapes):
            N, _, H, W = shape
            masks_per_feature_level = torch.ones((N, H, W), dtype=torch.bool, device=device)
            for img_idx, (h, w) in enumerate(image_sizes):
                masks_per_feature_level[
                    img_idx,
                    : int(np.ceil(float(h) / self.feature_strides[idx])),
                    : int(np.ceil(float(w) / self.feature_strides[idx])),
                ] = 0
            masks.append(masks_per_feature_level)
        return masks


def compute_vertical_instance_flags(ctrl_points, angle_threshold=45.0, aspect_threshold=1.5):
    """Classify GT instances by center-line geometry.

    Args:
        ctrl_points: Tensor of shape (N, P, 2), normalized or absolute coordinates.
    """
    if ctrl_points.numel() == 0:
        return torch.zeros((ctrl_points.shape[0],), dtype=torch.bool, device=ctrl_points.device)

    pts = ctrl_points.float()
    centered = pts - pts.mean(dim=1, keepdim=True)
    denom = max(pts.shape[1] - 1, 1)
    cov = torch.matmul(centered.transpose(1, 2), centered) / denom
    _, eigvecs = torch.linalg.eigh(cov)
    major = eigvecs[:, :, -1]

    angle = torch.rad2deg(torch.atan2(major[:, 1].abs(), major[:, 0].abs()))
    x_span = pts[:, :, 0].amax(dim=1) - pts[:, :, 0].amin(dim=1)
    y_span = pts[:, :, 1].amax(dim=1) - pts[:, :, 1].amin(dim=1)
    aspect = y_span / x_span.clamp(min=1e-6)
    return (angle >= angle_threshold) | (aspect >= aspect_threshold)


def detector_postprocess(results, output_height, output_width, min_size=None, max_size=None):
    """
    scale align
    """
    if min_size and max_size:
        # to eliminate the padding influence for ViTAE backbone results
        size = min_size * 1.0
        scale_img_size = min_size / min(output_width, output_height)
        if output_height < output_width:
            newh, neww = size, scale_img_size * output_width
        else:
            newh, neww = scale_img_size * output_height, size
        if max(newh, neww) > max_size:
            scale = max_size * 1.0 / max(newh, neww)
            newh = newh * scale
            neww = neww * scale
        neww = int(neww + 0.5)
        newh = int(newh + 0.5)
        scale_x, scale_y = (output_width / neww, output_height / newh)
    else:
        scale_x, scale_y = (output_width / results.image_size[1], output_height / results.image_size[0])

    # scale points
    if results.has("ctrl_points"):
        ctrl_points = results.ctrl_points
        ctrl_points[:, 0::2] *= scale_x
        ctrl_points[:, 1::2] *= scale_y

    if results.has("bd") and not isinstance(results.bd, list):
        bd = results.bd
        bd[..., 0::2] *= scale_x
        bd[..., 1::2] *= scale_y

    return results


@META_ARCH_REGISTRY.register()
class TransformerPureDetector(nn.Module):
    """
        Same as :class:`detectron2.modeling.ProposalNetwork`.
        Use one stage detector and a second stage for instance-wise prediction.
        """

    def __init__(self, cfg):
        super().__init__()

        self.device = torch.device(cfg.MODEL.DEVICE)
        N_steps = cfg.MODEL.TRANSFORMER.HIDDEN_DIM // 2
        self.test_score_threshold = cfg.MODEL.TRANSFORMER.INFERENCE_TH_TEST
        self.min_size_test = None
        self.max_size_test = None
        if cfg.MODEL.BACKBONE.NAME == "build_vitaev2_backbone":
            self.min_size_test = cfg.INPUT.MIN_SIZE_TEST
            self.max_size_test = cfg.INPUT.MAX_SIZE_TEST

        d2_backbone = MaskedBackbone(cfg)
        backbone = Joiner(
            d2_backbone,
            PositionalEncoding2D(N_steps, cfg.MODEL.TRANSFORMER.TEMPERATURE, normalize=True)
        )
        backbone.num_channels = d2_backbone.num_channels
        self.detection_transformer = DETECTION_TRANSFORMER(cfg, backbone)
        bezier_matcher, point_matcher = build_matcher(cfg)

        loss_cfg = cfg.MODEL.TRANSFORMER.LOSS
        sem_cfg = cfg.MODEL.DEEPSOLO_SEM
        self.routing_export = cfg.TEST.ROUTING_EXPORT
        vertical_cfg = cfg.MODEL.DEEPSOLO_VERTICAL
        self.vertical_enabled = vertical_cfg.ENABLED
        # LOSS_WEIGHT is an additive boost: vertical instances use 1 + LOSS_WEIGHT.
        self.vertical_loss_weight = vertical_cfg.LOSS_WEIGHT
        self.vertical_angle_threshold = vertical_cfg.ANGLE_THRESHOLD
        self.vertical_aspect_threshold = vertical_cfg.ASPECT_THRESHOLD
        weight_dict = {
            "loss_ce": loss_cfg.POINT_CLASS_WEIGHT,
            "loss_texts": loss_cfg.POINT_TEXT_WEIGHT,
            "loss_ctrl_points": loss_cfg.POINT_COORD_WEIGHT,
            "loss_bd_points": loss_cfg.BOUNDARY_WEIGHT,
        }

        enc_weight_dict = {
            "loss_bezier": loss_cfg.BEZIER_COORD_WEIGHT,
            "loss_ce": loss_cfg.BEZIER_CLASS_WEIGHT
        }

        if loss_cfg.AUX_LOSS:
            aux_weight_dict = {}
            # decoder aux loss
            for i in range(cfg.MODEL.TRANSFORMER.DEC_LAYERS - 1):
                aux_weight_dict.update(
                    {k + f'_{i}': v for k, v in weight_dict.items()}
                )
            # encoder aux loss
            aux_weight_dict.update(
                {k + f'_enc': v for k, v in enc_weight_dict.items()}
            )
            weight_dict.update(aux_weight_dict)

        if sem_cfg.ENABLED:
            weight_dict["loss_texts_sem"] = sem_cfg.LAMBDA_SEM

        enc_losses = ["labels", "beziers"]
        if cfg.MODEL.TRANSFORMER.BOUNDARY_HEAD:
            dec_losses = ["labels", "texts", "ctrl_points", "bd_points"]
        else:
            dec_losses = ["labels", "texts", "ctrl_points"]

        self.criterion = SetCriterion(
            self.detection_transformer.num_classes,
            bezier_matcher,
            point_matcher,
            weight_dict,
            enc_losses,
            cfg.MODEL.TRANSFORMER.LOSS.BEZIER_SAMPLE_POINTS,
            dec_losses,
            cfg.MODEL.TRANSFORMER.VOC_SIZE,
            self.detection_transformer.num_points,
            focal_alpha=loss_cfg.FOCAL_ALPHA,
            focal_gamma=loss_cfg.FOCAL_GAMMA,
            sem_enabled=sem_cfg.ENABLED,
            sem_tau=sem_cfg.TAU,
            helpfulness_margin=sem_cfg.HELPFULNESS_MARGIN,
            vertical_enabled=self.vertical_enabled,
            rausg_safe_loss_weight=sem_cfg.RAUSG_SAFE_LOSS_WEIGHT,
            rausg_low_entropy_threshold=sem_cfg.RAUSG_LOW_ENTROPY_THRESHOLD,
            rausg_low_risk_threshold=sem_cfg.RAUSG_LOW_RISK_THRESHOLD,
            rausg_high_entropy_threshold=sem_cfg.RAUSG_HIGH_ENTROPY_THRESHOLD,
            rausg_high_risk_threshold=sem_cfg.RAUSG_HIGH_RISK_THRESHOLD,
            rausg_high_risk_safe_floor=sem_cfg.RAUSG_HIGH_RISK_SAFE_FLOOR,
            rausg_high_risk_loss_weight=sem_cfg.RAUSG_HIGH_RISK_LOSS_WEIGHT,
        )

        pixel_mean = torch.Tensor(cfg.MODEL.PIXEL_MEAN).to(self.device).view(3, 1, 1)
        pixel_std = torch.Tensor(cfg.MODEL.PIXEL_STD).to(self.device).view(3, 1, 1)
        self.normalizer = lambda x: (x - pixel_mean) / pixel_std
        self.to(self.device)

    def preprocess_image(self, batched_inputs):
        """
        Normalize, pad and batch the input images.
        """
        images = [self.normalizer(x["image"].to(self.device)) for x in batched_inputs]
        images = ImageList.from_tensors(images)
        return images

    def forward(self, batched_inputs):
        """
        Args:
            batched_inputs: a list, batched outputs of :class:`DatasetMapper` .
                Each item in the list contains the inputs for one image.
                For now, each item in the list is a dict that contains:

                * image: Tensor, image in (C, H, W) format.
                * instances (optional): groundtruth :class:`Instances`
                * proposals (optional): :class:`Instances`, precomputed proposals.

                Other information that's included in the original dicts, such as:

                * "height", "width" (int): the output resolution of the model, used in inference.
                  See :meth:`postprocess` for details.
        """
        images = self.preprocess_image(batched_inputs)
        if self.training:
            gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
            targets = self.prepare_targets(gt_instances)
            output = self.detection_transformer(images)
            loss_dict = self.criterion(output, targets)
            weight_dict = self.criterion.weight_dict
            for k in loss_dict.keys():
                if k in weight_dict:
                    loss_dict[k] *= weight_dict[k]
            return loss_dict
        else:
            output = self.detection_transformer(images)
            ctrl_point_cls = output["pred_logits"]
            ctrl_point_coord = output["pred_ctrl_points"]
            ctrl_point_text = output["pred_text_logits"]
            visual_text = output.get("pred_visual_text_logits") if self.routing_export else None
            # Export the actual auxiliary semantic-head prediction.  When the
            # internal fidelity router is disabled, pred_text_logits already
            # comes from pred_fused_text_logits, so exporting the fused logits
            # here would make semantic_rec an alias of the base rec.
            semantic_text = output.get("pred_semantic_text_logits") if self.routing_export else None
            fidelity_route = output.get("pred_fidelity_route") if self.routing_export else None
            semantic_gate = output.get("pred_semantic_gate") if self.routing_export else None
            bd_points = output["pred_bd_points"]
            semantic_safe_score = output.get("pred_semantic_safe_score")
            layout_risk = output.get("pred_gate_layout_risk")
            visual_semantic_consistency = output.get("pred_visual_semantic_consistency")
            semantic_residual_norm = output.get("pred_semantic_residual_norm")
            results = self.inference(
                ctrl_point_cls,
                ctrl_point_coord,
                ctrl_point_text,
                bd_points,
                images.image_sizes,
                semantic_safe_score=semantic_safe_score,
                layout_risk=layout_risk,
                visual_semantic_consistency=visual_semantic_consistency,
                semantic_residual_norm=semantic_residual_norm,
                visual_text=visual_text,
                semantic_text=semantic_text,
                fidelity_route=fidelity_route,
                semantic_gate=semantic_gate,
            )
            processed_results = []
            for results_per_image, input_per_image, image_size in zip(results, batched_inputs, images.image_sizes):
                height = input_per_image.get("height", image_size[0])
                width = input_per_image.get("width", image_size[1])
                r = detector_postprocess(results_per_image, height, width, self.min_size_test, self.max_size_test)
                processed_results.append({"instances": r})

            return processed_results

    def prepare_targets(self, targets):
        new_targets = []
        for targets_per_image in targets:
            h, w = targets_per_image.image_size
            gt_classes = targets_per_image.gt_classes

            raw_beziers = targets_per_image.beziers
            raw_ctrl_points = targets_per_image.polyline
            raw_boundary = targets_per_image.boundary
            gt_texts = targets_per_image.texts
            gt_beziers = raw_beziers.reshape(-1, 4, 2) / \
                         torch.as_tensor([w, h], dtype=torch.float, device=self.device)[None, None, :]
            raw_ctrl_point_geometry = raw_ctrl_points.reshape(-1, self.detection_transformer.num_points, 2)
            gt_ctrl_points = raw_ctrl_point_geometry / \
                             torch.as_tensor([w, h], dtype=torch.float, device=self.device)[None, None, :]
            gt_boundary = raw_boundary.reshape(-1, self.detection_transformer.num_points, 4) / \
                          torch.as_tensor([w, h, w, h], dtype=torch.float, device=self.device)[None, None, :]
            target = {
                "labels": gt_classes,
                "beziers": gt_beziers,
                "ctrl_points": gt_ctrl_points,
                "texts": gt_texts,
                "bd_points": gt_boundary
            }
            if self.vertical_enabled:
                vertical_flags = compute_vertical_instance_flags(
                    raw_ctrl_point_geometry,
                    self.vertical_angle_threshold,
                    self.vertical_aspect_threshold,
                )
                instance_weights = torch.ones_like(gt_classes, dtype=torch.float, device=self.device)
                instance_weights = instance_weights + vertical_flags.float() * self.vertical_loss_weight
                target["vertical_flags"] = vertical_flags
                target["instance_weights"] = instance_weights
            new_targets.append(target)

        return new_targets

    def inference(
            self,
            ctrl_point_cls,
            ctrl_point_coord,
            ctrl_point_text,
            bd_points,
            image_sizes,
            semantic_safe_score=None,
            layout_risk=None,
            visual_semantic_consistency=None,
            semantic_residual_norm=None,
            visual_text=None,
            semantic_text=None,
            fidelity_route=None,
            semantic_gate=None,
    ):
        assert len(ctrl_point_cls) == len(image_sizes)
        results = []
        # cls shape: (b, nq, n_pts, voc_size)
        ctrl_point_text = torch.softmax(ctrl_point_text, dim=-1)
        visual_text = torch.softmax(visual_text, dim=-1) if visual_text is not None else None
        semantic_text = torch.softmax(semantic_text, dim=-1) if semantic_text is not None else None
        prob = ctrl_point_cls.mean(-2).sigmoid()
        scores, labels = prob.max(-1)

        diagnostics = {
            "semantic_safe_score": semantic_safe_score,
            "layout_risk": layout_risk,
            "visual_semantic_consistency": visual_semantic_consistency,
            "semantic_residual_norm": semantic_residual_norm,
            "semantic_gate": semantic_gate,
        }

        if bd_points is not None:
            for image_idx, (scores_per_image, labels_per_image, ctrl_point_per_image, ctrl_point_text_per_image, bd, image_size) in enumerate(zip(
                    scores, labels, ctrl_point_coord, ctrl_point_text, bd_points, image_sizes
            )
            ):
                selector = scores_per_image >= self.test_score_threshold
                scores_per_image = scores_per_image[selector]
                labels_per_image = labels_per_image[selector]
                ctrl_point_per_image = ctrl_point_per_image[selector]
                ctrl_point_text_per_image = ctrl_point_text_per_image[selector]
                bd = bd[selector]

                result = Instances(image_size)
                result.scores = scores_per_image
                result.pred_classes = labels_per_image
                result.rec_scores = ctrl_point_text_per_image
                ctrl_point_per_image[..., 0] *= image_size[1]
                ctrl_point_per_image[..., 1] *= image_size[0]
                result.ctrl_points = ctrl_point_per_image.flatten(1)
                _, text_pred = ctrl_point_text_per_image.topk(1)
                result.recs = text_pred.squeeze(-1)
                if visual_text is not None:
                    visual_scores = visual_text[image_idx][selector]
                    result.visual_rec_scores = visual_scores
                    result.visual_recs = visual_scores.topk(1)[1].squeeze(-1)
                if semantic_text is not None:
                    semantic_scores = semantic_text[image_idx][selector]
                    result.semantic_rec_scores = semantic_scores
                    result.semantic_recs = semantic_scores.topk(1)[1].squeeze(-1)
                if fidelity_route is not None:
                    result.fidelity_route = fidelity_route[image_idx][selector]
                if self.routing_export:
                    result.det_indices = torch.arange(
                        selector.shape[0], device=selector.device
                    )[selector]
                for field_name, tensor in diagnostics.items():
                    if tensor is not None:
                        setattr(result, field_name, tensor[image_idx][selector])
                bd[..., 0::2] *= image_size[1]
                bd[..., 1::2] *= image_size[0]
                result.bd = bd
                results.append(result)
            return results
        else:
            for image_idx, (scores_per_image, labels_per_image, ctrl_point_per_image, ctrl_point_text_per_image, image_size) in enumerate(zip(
                    scores, labels, ctrl_point_coord, ctrl_point_text, image_sizes
            )
            ):
                selector = scores_per_image >= self.test_score_threshold
                scores_per_image = scores_per_image[selector]
                labels_per_image = labels_per_image[selector]
                ctrl_point_per_image = ctrl_point_per_image[selector]
                ctrl_point_text_per_image = ctrl_point_text_per_image[selector]

                result = Instances(image_size)
                result.scores = scores_per_image
                result.pred_classes = labels_per_image
                result.rec_scores = ctrl_point_text_per_image
                ctrl_point_per_image[..., 0] *= image_size[1]
                ctrl_point_per_image[..., 1] *= image_size[0]
                result.ctrl_points = ctrl_point_per_image.flatten(1)
                _, text_pred = ctrl_point_text_per_image.topk(1)
                result.recs = text_pred.squeeze(-1)
                if visual_text is not None:
                    visual_scores = visual_text[image_idx][selector]
                    result.visual_rec_scores = visual_scores
                    result.visual_recs = visual_scores.topk(1)[1].squeeze(-1)
                if semantic_text is not None:
                    semantic_scores = semantic_text[image_idx][selector]
                    result.semantic_rec_scores = semantic_scores
                    result.semantic_recs = semantic_scores.topk(1)[1].squeeze(-1)
                if fidelity_route is not None:
                    result.fidelity_route = fidelity_route[image_idx][selector]
                if self.routing_export:
                    result.det_indices = torch.arange(
                        selector.shape[0], device=selector.device
                    )[selector]
                for field_name, tensor in diagnostics.items():
                    if tensor is not None:
                        setattr(result, field_name, tensor[image_idx][selector])
                result.bd = [None] * len(scores_per_image)
                results.append(result)
            return results
