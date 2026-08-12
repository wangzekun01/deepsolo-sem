import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from adet.layers.deformable_transformer import DeformableTransformer
from adet.utils.misc import (
    NestedTensor,
    inverse_sigmoid_offset,
    nested_tensor_from_tensor_list,
    sigmoid_offset
)
from adet.modeling.model.softchar_bigru_vsam_amgfn import (
    SoftCharBiGRUVSAMAMGFN,
)
from adet.modeling.model.utils import MLP


class DETECTION_TRANSFORMER(nn.Module):
    def __init__(self, cfg, backbone):
        super().__init__()
        self.device = torch.device(cfg.MODEL.DEVICE)

        self.backbone = backbone

        self.d_model = cfg.MODEL.TRANSFORMER.HIDDEN_DIM
        self.nhead = cfg.MODEL.TRANSFORMER.NHEADS
        self.num_encoder_layers = cfg.MODEL.TRANSFORMER.ENC_LAYERS
        self.num_decoder_layers = cfg.MODEL.TRANSFORMER.DEC_LAYERS
        self.dim_feedforward = cfg.MODEL.TRANSFORMER.DIM_FEEDFORWARD
        self.dropout = cfg.MODEL.TRANSFORMER.DROPOUT
        self.activation = "relu"
        self.return_intermediate_dec = True
        self.num_feature_levels = cfg.MODEL.TRANSFORMER.NUM_FEATURE_LEVELS
        self.dec_n_points = cfg.MODEL.TRANSFORMER.ENC_N_POINTS
        self.enc_n_points = cfg.MODEL.TRANSFORMER.DEC_N_POINTS
        self.pos_embed_scale = cfg.MODEL.TRANSFORMER.POSITION_EMBEDDING_SCALE
        self.num_classes = 1 # text or not text
        self.voc_size = cfg.MODEL.TRANSFORMER.VOC_SIZE
        self.sigmoid_offset = False

        self.num_proposals = cfg.MODEL.TRANSFORMER.NUM_QUERIES
        self.num_points = cfg.MODEL.TRANSFORMER.NUM_POINTS
        self.point_embed = nn.Embedding(self.num_proposals * self.num_points, self.d_model)

        self.transformer = DeformableTransformer(
            temp=cfg.MODEL.TRANSFORMER.TEMPERATURE,
            d_model=self.d_model,
            nhead=self.nhead,
            num_encoder_layers=self.num_encoder_layers,
            num_decoder_layers=self.num_decoder_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation=self.activation,
            return_intermediate_dec=self.return_intermediate_dec,
            num_feature_levels=self.num_feature_levels,
            dec_n_points=self.dec_n_points,
            enc_n_points=self.enc_n_points,
            num_proposals=self.num_proposals,
            num_points=self.num_points
        )

        if self.num_feature_levels > 1:
            strides = [8, 16, 32]
            if cfg.MODEL.BACKBONE.NAME == 'build_swin_backbone':
                if cfg.MODEL.SWIN.TYPE == 'tiny' or 'small':
                    num_channels = [192, 384, 768]
                else:
                    raise NotImplementedError
            elif cfg.MODEL.BACKBONE.NAME == 'build_vitaev2_backbone':
                if cfg.MODEL.ViTAEv2.TYPE == 'vitaev2_s':
                    num_channels = [128, 256, 512]
                else:
                    raise NotImplementedError
            else:
                num_channels = [512, 1024, 2048]

            num_backbone_outs = len(strides)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = num_channels[_]
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, self.d_model, kernel_size=1),
                        nn.GroupNorm(32, self.d_model),
                    )
                )
            for _ in range(self.num_feature_levels - num_backbone_outs):
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, self.d_model, kernel_size=3, stride=2, padding=1),
                        nn.GroupNorm(32, self.d_model),
                    )
                )
                in_channels = self.d_model
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            strides = [32]
            num_channels = [2048]
            self.input_proj = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(
                            num_channels[0], self.d_model, kernel_size=1),
                        nn.GroupNorm(32, self.d_model),
                    )
                ]
            )
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)
        self.aux_loss = cfg.MODEL.TRANSFORMER.AUX_LOSS

        # bezier center line proposal after the encoder
        # x_0, y_0, ... , x_3, y_3
        self.bezier_proposal_coord = MLP(self.d_model, self.d_model, 8, 3)
        self.bezier_proposal_class = nn.Linear(self.d_model, self.num_classes)  # text or non-text
        # task specific heads after the decoder
        self.ctrl_point_coord = MLP(self.d_model, self.d_model, 2, 3)
        self.ctrl_point_class = nn.Linear(self.d_model, self.num_classes)  # text or non-text
        self.ctrl_point_text = nn.Linear(self.d_model, self.voc_size + 1)  # specific character class for each point
        self.boundary_head_on = cfg.MODEL.TRANSFORMER.BOUNDARY_HEAD
        if self.boundary_head_on:
            self.boundary_offset = MLP(self.d_model, self.d_model, 4, 3)  # to rebuild the text boundary from queries

        prior_prob = 0.01
        bias_value = -np.log((1 - prior_prob) / prior_prob)
        self.bezier_proposal_class.bias.data = torch.ones(self.num_classes) * bias_value
        self.ctrl_point_class.bias.data = torch.ones(self.num_classes) * bias_value
        self.ctrl_point_text.bias.data = torch.ones(self.voc_size + 1) * bias_value

        nn.init.constant_(self.bezier_proposal_coord.layers[-1].weight.data, 0)
        nn.init.constant_(self.bezier_proposal_coord.layers[-1].bias.data, 0)
        self.transformer.bezier_coord_embed = self.bezier_proposal_coord
        self.transformer.bezier_class_embed = self.bezier_proposal_class

        nn.init.constant_(self.ctrl_point_coord.layers[-1].weight.data, 0)
        nn.init.constant_(self.ctrl_point_coord.layers[-1].bias.data, 0)
        if self.boundary_head_on:
            nn.init.constant_(self.boundary_offset.layers[-1].weight.data, 0)
            nn.init.constant_(self.boundary_offset.layers[-1].bias.data, 0)

        ######################################################################
        # shared prediction heads
        ######################################################################
        num_pred = self.num_decoder_layers
        self.ctrl_point_coord = nn.ModuleList(
            [self.ctrl_point_coord for _ in range(num_pred)]
        )
        self.ctrl_point_class = nn.ModuleList(
            [self.ctrl_point_class for _ in range(num_pred)]
        )
        self.ctrl_point_text = nn.ModuleList(
            [self.ctrl_point_text for _ in range(num_pred)]
        )
        if self.boundary_head_on:
            self.boundary_offset = nn.ModuleList(
                [self.boundary_offset for _ in range(num_pred)]
            )

        self.transformer.decoder.ctrl_point_coord = self.ctrl_point_coord

        sem_cfg = cfg.MODEL.DEEPSOLO_SEM
        self.deepsolo_sem_enabled = sem_cfg.ENABLED
        self.deepsolo_sem_condition_on_entropy = sem_cfg.CONDITION_ON_ENTROPY
        self.deepsolo_sem_condition_on_geometry = False
        if self.deepsolo_sem_enabled:
            if sem_cfg.MODE != "softchar_bigru_vsam_amgfn":
                raise ValueError(
                    "This release supports only MODE=softchar_bigru_vsam_amgfn."
                )
            self.semantic_fusion = SoftCharBiGRUVSAMAMGFN(
                hidden_dim=self.d_model,
                num_classes=self.voc_size + 1,
                char_embed_dim=sem_cfg.SOFTCHAR_EMBED_DIM,
                gru_hidden_dim=sem_cfg.SOFTCHAR_GRU_HIDDEN_DIM,
                gru_num_layers=sem_cfg.SOFTCHAR_GRU_NUM_LAYERS,
                detach_visual_probs=sem_cfg.SOFTCHAR_DETACH_VISUAL_PROBS,
                char_temperature=sem_cfg.SOFTCHAR_TEMPERATURE,
                freeze_context=sem_cfg.SOFTCHAR_FREEZE_CONTEXT,
                posterior_only=sem_cfg.SOFTCHAR_POSTERIOR_ONLY,
                train_mask_ratio=sem_cfg.SOFTCHAR_TRAIN_MASK_RATIO,
                dropout=sem_cfg.DROPOUT,
                max_position=sem_cfg.MAX_POSITION,
                num_heads=sem_cfg.AMGFN_NUM_HEADS,
                use_amgfn=sem_cfg.USE_AMGFN,
                condition_on_entropy=sem_cfg.CONDITION_ON_ENTROPY,
                condition_on_semantic_confidence=False,
                zero_init_residual=sem_cfg.ZERO_INIT_RESIDUAL,
                residual_alpha=sem_cfg.RESIDUAL_ALPHA,
            )
            self.deepsolo_sem_save_gate = sem_cfg.SAVE_GATE
        else:
            self.semantic_fusion = None
            self.deepsolo_sem_save_gate = False

        self.to(self.device)

    def forward(self, samples: NestedTensor):
        """ The forward expects a NestedTensor, which consists of:
               - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
               - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels
        """
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        features, pos = self.backbone(samples)

        srcs = []
        masks = []
        for l, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[l](src))
            masks.append(mask)
            assert mask is not None
        if self.num_feature_levels > len(srcs):
            _len_srcs = len(srcs)
            for l in range(_len_srcs, self.num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](features[-1].tensors)
                else:
                    src = self.input_proj[l](srcs[-1])
                m = masks[0]
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                srcs.append(src)
                masks.append(mask)
                pos.append(pos_l)

        # (n_proposal x n_pts, d_model) -> (n_proposal, n_pts, d_model)
        point_embed = self.point_embed.weight.reshape((self.num_proposals, self.num_points, self.d_model)) # not shared

        (
            hs,
            init_reference,
            inter_references,
            enc_outputs_class,
            enc_outputs_coord_unact
        ) = self.transformer(srcs, masks, pos, point_embed)

        outputs_texts = []
        outputs_coords = []
        outputs_classes = []
        if self.deepsolo_sem_enabled:
            outputs_semantic_texts = []
            outputs_fused_texts = []
            outputs_gates = []
            outputs_safe_scores = []
            outputs_consistencies = []
            outputs_residual_norms = []
            outputs_entropy_conditions = []
            outputs_layout_risks = []
            outputs_visual_texts = []
        if self.boundary_head_on:
            outputs_bd_coords = []

        for lvl in range(hs.shape[0]):
            if lvl == 0:
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            # hs shape: (bs, n_proposal, n_pts, d_model)
            reference = inverse_sigmoid_offset(reference, offset=self.sigmoid_offset)
            outputs_class = self.ctrl_point_class[lvl](hs[lvl])
            if self.deepsolo_sem_enabled:
                gate_condition = None
                visual_logits = None
                entropy_condition = None
                layout_risk = None
                visual_logits = self.ctrl_point_text[lvl](hs[lvl])
                fusion_out = self.semantic_fusion(hs[lvl], visual_logits=visual_logits)
                if self.deepsolo_sem_condition_on_entropy and visual_logits is not None:
                    entropy_condition = self._normalized_text_entropy(visual_logits)
                if self.deepsolo_sem_condition_on_geometry:
                    layout_risk = self._reference_layout_risk(reference.sigmoid())
                text_feature = fusion_out["fused"]
                fused_text = self.ctrl_point_text[lvl](text_feature)
                semantic_text = fusion_out["semantic_logits"]
                outputs_text = fused_text
                gate = fusion_out["gate"]
                safe_score = fusion_out["safe_score"]
                consistency = fusion_out["visual_semantic_consistency"]
                residual_norm = fusion_out["semantic_residual_norm"]
            else:
                text_feature = hs[lvl]
                outputs_text = self.ctrl_point_text[lvl](text_feature)  # bs, n_proposal, n_pts, voc_size
            tmp = self.ctrl_point_coord[lvl](hs[lvl])
            if self.boundary_head_on:
                tmp_bd = self.boundary_offset[lvl](hs[lvl])

            if reference.shape[-1] == 2:
                tmp += reference
                if self.boundary_head_on:
                    tmp_bd += reference.repeat(1, 1, 1, 2)
            else:
                raise NotImplementedError

            outputs_coord = sigmoid_offset(tmp, offset=self.sigmoid_offset)
            if self.boundary_head_on:
                outputs_bd_coord = sigmoid_offset(tmp_bd, offset=self.sigmoid_offset)
                outputs_bd_coords.append(outputs_bd_coord)

            outputs_classes.append(outputs_class)
            outputs_texts.append(outputs_text)
            outputs_coords.append(outputs_coord)
            if self.deepsolo_sem_enabled:
                outputs_semantic_texts.append(semantic_text)
                outputs_fused_texts.append(fused_text)
                outputs_gates.append(gate)
                outputs_safe_scores.append(safe_score)
                outputs_consistencies.append(consistency)
                outputs_residual_norms.append(residual_norm)
                if entropy_condition is not None:
                    outputs_entropy_conditions.append(entropy_condition)
                if layout_risk is not None:
                    outputs_layout_risks.append(layout_risk)
                outputs_visual_texts.append(visual_logits)

        outputs_class = torch.stack(outputs_classes)
        outputs_text = torch.stack(outputs_texts)
        outputs_coord = torch.stack(outputs_coords)
        if self.deepsolo_sem_enabled:
            outputs_semantic_text = torch.stack(outputs_semantic_texts)
            outputs_gate = torch.stack(outputs_gates)
            outputs_safe_score = torch.stack(outputs_safe_scores)
            outputs_consistency = torch.stack(outputs_consistencies)
            outputs_residual_norm = torch.stack(outputs_residual_norms)
            if outputs_entropy_conditions:
                outputs_entropy_condition = torch.stack(outputs_entropy_conditions)
            if outputs_layout_risks:
                outputs_layout_risk = torch.stack(outputs_layout_risks)
            outputs_visual_text = torch.stack(outputs_visual_texts)
        if self.boundary_head_on:
            outputs_bd_coord = torch.stack(outputs_bd_coords)

        out = {
            'pred_logits': outputs_class[-1],
            'pred_text_logits': outputs_text[-1],
            'pred_ctrl_points': outputs_coord[-1],
            'pred_bd_points': outputs_bd_coord[-1] if self.boundary_head_on else None
        }
        if self.deepsolo_sem_enabled:
            out["pred_visual_text_logits"] = outputs_visual_text[-1]
            out["pred_semantic_text_logits"] = outputs_semantic_text[-1]
            out["pred_fused_text_logits"] = outputs_fused_texts[-1]
            out["pred_semantic_gate"] = outputs_gate[-1]
            out["pred_semantic_safe_score"] = outputs_safe_score[-1]
            out["pred_visual_semantic_consistency"] = outputs_consistency[-1]
            out["pred_semantic_residual_norm"] = outputs_residual_norm[-1]
            if outputs_entropy_conditions:
                out["pred_gate_entropy_condition"] = outputs_entropy_condition[-1]
            if outputs_layout_risks:
                out["pred_gate_layout_risk"] = outputs_layout_risk[-1]

        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(
                outputs_class,
                outputs_text,
                outputs_coord,
                outputs_bd_coord if self.boundary_head_on else None
            )

        enc_outputs_coord = enc_outputs_coord_unact.sigmoid()
        out['enc_outputs'] = {
            'pred_logits': enc_outputs_class,
            'pred_beziers': enc_outputs_coord
        }

        return out

    def _build_gate_condition(self, visual_logits, reference):
        conditions = []
        if self.deepsolo_sem_condition_on_entropy:
            if visual_logits is None:
                raise ValueError("entropy gate condition requires visual_logits")
            conditions.append(self._normalized_text_entropy(visual_logits))

        if self.deepsolo_sem_condition_on_geometry:
            reference_points = reference.sigmoid()
            conditions.append(self._reference_layout_risk(reference_points))

        if not conditions:
            return None
        return torch.cat(conditions, dim=-1)

    @staticmethod
    def _normalized_text_entropy(visual_logits):
        prob = torch.softmax(visual_logits.detach(), dim=-1)
        entropy = -(prob * torch.log(prob.clamp(min=1e-6))).sum(dim=-1, keepdim=True)
        return entropy / np.log(float(prob.size(-1)))

    @staticmethod
    def _reference_layout_risk(reference):
        x = reference[..., 0]
        y = reference[..., 1]
        dx = x[..., -1] - x[..., 0]
        dy = y[..., -1] - y[..., 0]
        endpoint_verticality = dy.abs() / torch.sqrt(dx.pow(2) + dy.pow(2) + 1e-6)
        x_span = x.max(dim=-1).values - x.min(dim=-1).values
        y_span = y.max(dim=-1).values - y.min(dim=-1).values
        span_verticality = y_span / (x_span + y_span + 1e-6)
        center = torch.stack([x, y], dim=-1)
        start = center[..., :1, :]
        end = center[..., -1:, :]
        denom = torch.sqrt(((end - start).pow(2)).sum(dim=-1, keepdim=True)).clamp(min=1e-6)
        line_vec = (end - start) / denom
        rel = center - start
        projection = (rel * line_vec).sum(dim=-1, keepdim=True) * line_vec
        distance = torch.sqrt(((rel - projection).pow(2)).sum(dim=-1) + 1e-6)
        curvature = (distance.mean(dim=-1) / denom.squeeze(-1).squeeze(-1)).clamp(max=1.0)
        if curvature.dim() > endpoint_verticality.dim():
            curvature = curvature.squeeze(-1)
        difficulty = (0.4 * endpoint_verticality + 0.4 * span_verticality + 0.2 * curvature).clamp(0.0, 1.0)
        return difficulty.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, reference.size(-2), -1)

    def _reference_geometry_condition(self, reference):
        return self._reference_layout_risk(reference.sigmoid())

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_text, outputs_coord, outputs_bd_coord):
        if outputs_bd_coord is not None:
            return [
                {'pred_logits': a, 'pred_text_logits': b, 'pred_ctrl_points': c, 'pred_bd_points': d}
                for a, b, c, d in zip(outputs_class[:-1], outputs_text[:-1], outputs_coord[:-1], outputs_bd_coord[:-1])
            ]
        else:
            return [
                {'pred_logits': a, 'pred_text_logits': b, 'pred_ctrl_points': c}
                for a, b, c in zip(outputs_class[:-1], outputs_text[:-1], outputs_coord[:-1])
            ]
