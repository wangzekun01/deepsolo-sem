import torch
import torch.nn.functional as F
from torch import nn


class SoftCharBiGRUVSAMAMGFN(nn.Module):
    """Lightweight soft-character context encoder with AMGFN fusion.

    The semantic branch consumes both continuous point-wise visual prompts and
    the complete visual character posterior. It never converts predictions to
    hard character IDs, so visual uncertainty is preserved and the branch
    remains differentiable.
    """

    mode = "softchar_bigru_vsam_amgfn"

    def __init__(
        self,
        hidden_dim,
        num_classes,
        char_embed_dim=128,
        gru_hidden_dim=128,
        gru_num_layers=2,
        detach_visual_probs=True,
        char_temperature=1.0,
        freeze_context=False,
        posterior_only=False,
        train_mask_ratio=0.0,
        dropout=0.0,
        max_position=128,
        num_heads=8,
        use_amgfn=True,
        condition_on_entropy=False,
        condition_on_semantic_confidence=False,
        zero_init_residual=False,
        residual_alpha=1.0,
    ):
        super().__init__()
        if char_embed_dim <= 0 or gru_hidden_dim <= 0:
            raise ValueError("soft-character dimensions must be positive")
        if gru_num_layers <= 0:
            raise ValueError("gru_num_layers must be positive")
        if char_temperature <= 0.0:
            raise ValueError("char_temperature must be positive")
        if train_mask_ratio < 0.0 or train_mask_ratio > 1.0:
            raise ValueError("train_mask_ratio must be in [0, 1]")
        if residual_alpha <= 0.0 or residual_alpha > 1.0:
            raise ValueError("invalid residual alpha")

        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.max_position = max_position
        self.detach_visual_probs = detach_visual_probs
        self.char_temperature = float(char_temperature)
        self.freeze_context = freeze_context
        self.posterior_only = posterior_only
        self.train_mask_ratio = float(train_mask_ratio)
        self.use_amgfn = use_amgfn
        self.condition_on_entropy = condition_on_entropy
        self.condition_on_semantic_confidence = condition_on_semantic_confidence
        self.residual_alpha = float(residual_alpha)

        # VSAM: map each point-wise visual feature into the same compact space
        # as the expected embedding of its full character distribution.
        self.visual_to_char = None
        if not self.posterior_only:
            self.visual_to_char = nn.Sequential(
                nn.Linear(hidden_dim, char_embed_dim),
                nn.LayerNorm(char_embed_dim),
            )
        self.char_embedding = nn.Embedding(num_classes, char_embed_dim)
        nn.init.normal_(self.char_embedding.weight, std=0.02)
        self.prompt_position = nn.Parameter(
            torch.zeros(1, max_position, char_embed_dim)
        )
        nn.init.normal_(self.prompt_position, std=0.02)

        self.context_encoder = nn.GRU(
            input_size=char_embed_dim,
            hidden_size=gru_hidden_dim,
            num_layers=gru_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_num_layers > 1 else 0.0,
        )
        self.from_context = nn.Sequential(
            nn.Linear(gru_hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        if freeze_context:
            for module in (self.char_embedding, self.context_encoder):
                for parameter in module.parameters():
                    parameter.requires_grad = False
            # The position prompt is part of the frozen context input. Leaving
            # it trainable would require a cuDNN-RNN backward pass through an
            # encoder intentionally held in eval mode.
            self.prompt_position.requires_grad = False
            self.context_encoder.eval()

        if self.use_amgfn:
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=False,
            )
            self.cross_norm = nn.LayerNorm(hidden_dim)
            self.gate_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            # Preserve the original conservative AMGFN initialization.
            nn.init.constant_(self.gate_mlp[-1].weight, 0.0)
            nn.init.constant_(self.gate_mlp[-1].bias, -2.0)
            if self.condition_on_entropy:
                # A positive monotone uncertainty term.  The previous generic
                # conditioning used ``entropy - 0.5`` even though normalized
                # OCR-character entropy is normally close to 0.10; this made
                # the intended signal a mostly constant negative offset.  The
                # centre is fixed before training and the softplus
                # parametrization prevents an uncertainty-inverting scale.
                self.entropy_gate_raw_scale = nn.Parameter(torch.tensor(1.8545865))
                self.entropy_gate_center = 0.10
            if self.condition_on_semantic_confidence:
                self.semantic_confidence_gate_scale = nn.Parameter(
                    torch.tensor(2.0)
                )
        else:
            if condition_on_entropy or condition_on_semantic_confidence:
                raise ValueError(
                    "entropy/confidence-conditioned gating requires USE_AMGFN=True"
                )
            self.vsam_residual_logit = nn.Parameter(torch.tensor(-2.0))

        self.semantic_classifier = nn.Linear(hidden_dim, num_classes)
        self.semantic_residual_scale = (
            nn.Parameter(torch.zeros(1)) if zero_init_residual else None
        )

    def forward(self, fv, visual_logits=None, gate_condition=None):
        del gate_condition
        if visual_logits is None:
            raise ValueError(
                "soft-character BiGRU requires point-wise visual character logits"
            )
        if fv.dim() == 3:
            fv_4d = fv.unsqueeze(1)
            logits_4d = visual_logits.unsqueeze(1)
            squeeze_query_dim = True
        elif fv.dim() == 4:
            fv_4d = fv
            logits_4d = visual_logits
            squeeze_query_dim = False
        else:
            raise ValueError("fv must have shape [B,T,D] or [B,Q,T,D]")
        if logits_4d.dim() != 4:
            raise ValueError(
                "visual_logits must have shape [B,T,C] or [B,Q,T,C]"
            )
        if fv_4d.size(-1) != self.hidden_dim:
            raise ValueError("fv hidden dimension does not match the fusion module")
        if fv_4d.shape[:-1] != logits_4d.shape[:-1]:
            raise ValueError("visual feature and character-logit sequences must align")
        if logits_4d.size(-1) != self.num_classes:
            raise ValueError("visual character-logit vocabulary does not match")

        batch_size, num_queries, sequence_length, _ = fv_4d.shape
        if sequence_length > self.max_position:
            raise ValueError("sequence length exceeds soft-character max_position")

        visual_sequence = fv_4d.reshape(
            batch_size * num_queries, sequence_length, self.hidden_dim
        )
        flat_visual_logits = logits_4d.reshape(
            batch_size * num_queries, sequence_length, self.num_classes
        )
        visual_prob = torch.softmax(
            flat_visual_logits / self.char_temperature, dim=-1
        )
        if self.detach_visual_probs:
            visual_prob = visual_prob.detach()
        visual_prob = self._mask_visual_prob(visual_prob)

        # Expected character embedding keeps alternatives such as O/0 and I/l/1
        # instead of committing to a non-differentiable argmax transcript.
        soft_characters = torch.matmul(visual_prob, self.char_embedding.weight)
        soft_prompts = soft_characters
        if self.visual_to_char is not None:
            soft_prompts = self.visual_to_char(visual_sequence) + soft_prompts
        soft_prompts = soft_prompts + self.prompt_position[:, :sequence_length]
        context_sequence, _ = self.context_encoder(soft_prompts)
        semantic_sequence = self.from_context(context_sequence)
        semantic_logits = self.semantic_classifier(semantic_sequence)

        if self.use_amgfn:
            visual_tbd = visual_sequence.transpose(0, 1)
            semantic_tbd = semantic_sequence.transpose(0, 1)
            attended_tbd, _ = self.cross_attention(
                query=visual_tbd,
                key=semantic_tbd,
                value=semantic_tbd,
                need_weights=False,
            )
            attended_sequence = attended_tbd.transpose(0, 1)
            aligned_sequence = self.cross_norm(
                visual_sequence + attended_sequence
            )
            gate_input = torch.cat(
                [
                    visual_sequence,
                    aligned_sequence,
                    visual_sequence * aligned_sequence,
                ],
                dim=-1,
            )
            gate_logits = self.gate_mlp(gate_input)
            if self.condition_on_entropy:
                entropy_prob = torch.softmax(flat_visual_logits.detach(), dim=-1)
                visual_entropy = -(
                    entropy_prob * torch.log(entropy_prob.clamp(min=1e-6))
                ).sum(dim=-1, keepdim=True)
                visual_entropy = visual_entropy / torch.log(
                    torch.tensor(
                        float(entropy_prob.size(-1)),
                        device=entropy_prob.device,
                        dtype=entropy_prob.dtype,
                    )
                )
                gate_logits = gate_logits + F.softplus(
                    self.entropy_gate_raw_scale
                ) * (visual_entropy - self.entropy_gate_center)
            if self.condition_on_semantic_confidence:
                semantic_prob = torch.softmax(semantic_logits.detach(), dim=-1)
                semantic_confidence = semantic_prob.max(
                    dim=-1, keepdim=True
                ).values
                gate_logits = gate_logits + self.semantic_confidence_gate_scale * (
                    semantic_confidence - 0.5
                )
            semantic_gate = torch.sigmoid(gate_logits)
        else:
            aligned_sequence = semantic_sequence
            semantic_gate = torch.sigmoid(self.vsam_residual_logit).expand_as(
                visual_sequence
            )

        semantic_residual = (
            self.residual_alpha
            * semantic_gate
            * (aligned_sequence - visual_sequence)
        )
        if self.semantic_residual_scale is not None:
            semantic_residual = self.semantic_residual_scale * semantic_residual
        fused_sequence = visual_sequence + semantic_residual

        consistency = self._visual_semantic_consistency(
            visual_sequence, semantic_sequence
        )
        residual_norm = (
            aligned_sequence - visual_sequence
        ).norm(dim=-1, keepdim=True)

        def restore(tensor):
            tensor = tensor.reshape(
                batch_size, num_queries, sequence_length, -1
            )
            return tensor.squeeze(1) if squeeze_query_dim else tensor

        return {
            "fused": restore(fused_sequence),
            "semantic": restore(semantic_sequence),
            "gate": restore(semantic_gate),
            "safe_score": restore(torch.ones_like(consistency)),
            "visual_semantic_consistency": restore(consistency),
            "semantic_residual_norm": restore(residual_norm),
            "semantic_logits": restore(semantic_logits),
        }

    def _mask_visual_prob(self, visual_prob):
        """Apply train-only character occlusion without changing inference.

        Among selected positions, 50% become uniform distributions, 30% become
        random one-hot character hypotheses, and 20% remain unchanged. This
        forces the bidirectional encoder to use surrounding characters while
        preserving the standard masking convention's train/test stability.
        """
        if not self.training or self.train_mask_ratio <= 0.0:
            return visual_prob

        selected = torch.rand(
            visual_prob.shape[:-1] + (1,), device=visual_prob.device
        ) < self.train_mask_ratio
        mask_kind = torch.rand(
            visual_prob.shape[:-1] + (1,), device=visual_prob.device
        )
        uniform_prob = torch.full_like(
            visual_prob, 1.0 / float(self.num_classes)
        )
        random_ids = torch.randint(
            low=0,
            high=self.num_classes,
            size=visual_prob.shape[:-1],
            device=visual_prob.device,
        )
        random_prob = F.one_hot(
            random_ids, num_classes=self.num_classes
        ).to(dtype=visual_prob.dtype)

        use_uniform = selected & (mask_kind < 0.5)
        use_random = selected & (mask_kind >= 0.5) & (mask_kind < 0.8)
        visual_prob = torch.where(use_uniform, uniform_prob, visual_prob)
        visual_prob = torch.where(use_random, random_prob, visual_prob)
        return visual_prob

    @staticmethod
    def _visual_semantic_consistency(visual, semantic):
        visual = F.normalize(visual, dim=-1)
        semantic = F.normalize(semantic, dim=-1)
        return ((visual * semantic).sum(dim=-1, keepdim=True) + 1.0) * 0.5

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_context:
            self.context_encoder.eval()
        return self
