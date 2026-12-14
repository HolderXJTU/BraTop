"""Voxel encoding, topology learning, masked pretraining, and training losses."""
from __future__ import annotations

import math
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = ['BrainEncoder', 'BraTop', 'TopologyGraph', 'MaskedVoxelAutoencoder', 'transfer_encoder', 'bra_top_loss', 'cosine_rows', 'knn_row_softmax']


# Voxel encoder

def validate_matrix(x: Tensor, name: str, width: int | None = None) -> None:
    if not isinstance(x, Tensor) or x.ndim != 2:
        raise ValueError(f"{name} must be a rank-two tensor")
    if x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"{name} cannot have an empty dimension")
    if width is not None and x.shape[1] != width:
        raise ValueError(f"{name} has width {x.shape[1]}; expected {width}")
    if not x.is_floating_point() or not bool(torch.isfinite(x).all()):
        raise ValueError(f"{name} must contain finite floating-point values")


class BrainEncoder(nn.Module):
    """Encode one fixed-order subject voxel vector as nonoverlapping patches."""

    def __init__(
        self,
        num_voxels: int,
        patch_size: int = 32,
        embed_dim: int = 512,
        depth: int = 30,
        num_heads: int = 8,
        mlp_dim: int = 1024,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        for name, value in {
            "num_voxels": num_voxels, "patch_size": patch_size,
            "embed_dim": embed_dim, "depth": depth,
            "num_heads": num_heads, "mlp_dim": mlp_dim,
        }.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.num_voxels = num_voxels
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_patches = math.ceil(num_voxels / patch_size)
        self.config = dict(
            num_voxels=num_voxels, patch_size=patch_size, embed_dim=embed_dim,
            depth=depth, num_heads=num_heads, mlp_dim=mlp_dim, dropout=dropout,
        )
        self.patch_projection = nn.Linear(patch_size, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=mlp_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=depth, norm=nn.LayerNorm(embed_dim),
            enable_nested_tensor=False,
        )
        valid = torch.arange(self.num_patches * patch_size) < num_voxels
        self.register_buffer("valid_voxels", valid.reshape(self.num_patches, patch_size), persistent=False)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        # TransformerEncoder clones a layer: initialize each layer independently.
        for block in self.transformer.layers:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.xavier_uniform_(block.self_attn.out_proj.weight)
            nn.init.xavier_uniform_(block.linear1.weight)
            nn.init.xavier_uniform_(block.linear2.weight)

    def patchify(self, x: Tensor) -> Tensor:
        validate_matrix(x, "fmri", self.num_voxels)
        padding = self.num_patches * self.patch_size - self.num_voxels
        return F.pad(x, (0, padding)).reshape(x.shape[0], self.num_patches, self.patch_size)

    def embed_patches(self, x: Tensor) -> Tensor:
        return self.patch_projection(self.patchify(x))

    def encode_tokens(self, tokens: Tensor, patch_indices: Tensor | None = None) -> Tensor:
        """Encode supplied patch tokens only; result includes the leading CLS.

        For MAE, ``patch_indices`` gives the original positions of visible tokens.
        No masked tokens are passed to this Transformer.
        """
        if tokens.ndim != 3 or tokens.shape[2] != self.embed_dim or tokens.shape[1] < 1:
            raise ValueError("tokens must have shape [batch, visible_patches, embed_dim]")
        batch, count, _ = tokens.shape
        if patch_indices is None:
            if count != self.num_patches:
                raise ValueError("patch_indices are required for a patch subset")
            positions = self.pos_embed[:, 1:].expand(batch, -1, -1)
        else:
            if patch_indices.shape != (batch, count) or patch_indices.dtype != torch.long:
                raise ValueError("patch_indices must be int64 [batch, visible_patches]")
            if bool(((patch_indices < 0) | (patch_indices >= self.num_patches)).any()):
                raise ValueError("patch_indices are out of range")
            positions = self.pos_embed[:, 1:].expand(batch, -1, -1).gather(
                1, patch_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            )
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(batch, -1, -1)
        return self.transformer(torch.cat((cls, tokens + positions), dim=1))

    def forward(self, x: Tensor) -> Tensor:
        return self.encode_tokens(self.embed_patches(x))[:, 0]


# Topology graph

def cosine_rows(x: Tensor, y: Tensor, eps: float = 1e-8) -> Tensor:
    """All row-pair cosine similarities; zero vectors map to zero similarities."""
    validate_matrix(x, "cosine x")
    validate_matrix(y, "cosine y")
    if x.shape[1] != y.shape[1]:
        raise ValueError("cosine inputs must share their feature dimension")
    return F.normalize(x, dim=-1, eps=eps) @ F.normalize(y, dim=-1, eps=eps).T


def knn_row_softmax(similarities: Tensor, k: int, include_self: bool = False) -> Tensor:
    """Apply row-wise softmax to the k nearest neighbors.
    
    Ties prefer smaller reference indices. The neighbor count is capped at the
    number of available nodes after applying the self-edge policy."""
    validate_matrix(similarities, "similarities")
    if similarities.shape[0] != similarities.shape[1]:
        raise ValueError("reference affinity must be square")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    n = similarities.shape[0]
    effective_k = min(k, n if include_self else n - 1)
    if effective_k < 1:
        raise ValueError("at least two reference nodes are needed without self edges")
    ranking = similarities
    if not include_self:
        ranking = similarities.masked_fill(torch.eye(n, device=similarities.device, dtype=torch.bool), -torch.inf)
    selected = torch.argsort(ranking, dim=-1, descending=True, stable=True)[:, :effective_k]
    retained_values = ranking.gather(1, selected)
    return torch.zeros_like(similarities).scatter(1, selected, retained_values.softmax(dim=-1))


class TopologyGraph(nn.Module):
    """Trainable n-by-n gates tied to a fixed ordered training reference bank."""

    def __init__(
        self, n_references: int, k_neighbors: int = 35, omega: float = 2.0,
        mu: float = 1e-4, include_self: bool = False,
        inter_include_self: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(n_references, int) or isinstance(n_references, bool) or n_references < 1:
            raise ValueError("n_references must be a positive integer")
        if not isinstance(k_neighbors, int) or isinstance(k_neighbors, bool) or k_neighbors < 1:
            raise ValueError("k_neighbors must be a positive integer")
        if n_references < 2 and not include_self:
            raise ValueError("at least two references are required when include_self=False")
        if not all(math.isfinite(float(x)) for x in (omega, mu)):
            raise ValueError("omega and mu must be finite")
        self.n_references = n_references
        self.k_neighbors = k_neighbors
        self.omega = omega
        self.mu = mu
        self.include_self = include_self
        self.inter_include_self = inter_include_self
        self.config = dict(
            k_neighbors=k_neighbors, omega=omega, mu=mu,
            include_self=include_self, inter_include_self=inter_include_self,
        )
        # Initialize reference gates to identity matrices.
        self.U_k = nn.Parameter(torch.eye(n_references))
        self.U_r = nn.Parameter(torch.eye(n_references))
        self.U_b = nn.Parameter(torch.eye(n_references))

    def forward(self, k: Tensor, r: Tensor) -> dict[str, Tensor]:
        validate_matrix(k, "reference visual features")
        validate_matrix(r, "reference semantic features")
        if k.shape[0] != self.n_references or r.shape[0] != self.n_references:
            raise ValueError("reference node count differs from the fixed dictionary")
        pf_vv, pf_ss = cosine_rows(k, k), cosine_rows(r, r)
        e_v = knn_row_softmax(pf_vv, self.k_neighbors, self.include_self)
        e_s = knn_row_softmax(pf_ss, self.k_neighbors, self.include_self)
        f_k, f_r = (pf_vv - e_v).abs(), (pf_ss - e_s).abs()
        ehat_v = torch.sigmoid(e_v @ self.U_k + f_k) * e_v
        ehat_s = torch.sigmoid(e_s @ self.U_r + f_r) * e_s
        l_v = (ehat_v @ (ehat_v.T * ehat_v)).softmax(dim=-1)
        l_s = (ehat_s @ (ehat_s.T * ehat_s)).softmax(dim=-1)
        pe_vv, pe_ss = cosine_rows(l_v, l_v), cosine_rows(l_s, l_s)
        p_vv = self.omega * pf_vv + self.mu * pe_vv
        p_ss = self.omega * pf_ss + self.mu * pe_ss
        p_vs = cosine_rows(p_vv, p_ss)
        p_sv = p_vs.T
        e_vs = knn_row_softmax(p_vs, self.k_neighbors, self.inter_include_self)
        e_sv = knn_row_softmax(p_sv, self.k_neighbors, self.inter_include_self)
        phi = 0.5 * (e_vs + e_sv.T)
        f_b = (e_vs - e_sv.T).abs()
        # Eq. 10 uses left multiplication by U_b.
        reinforce = self.U_b @ phi + f_b
        gate = torch.sigmoid(reinforce)
        ehat_vs, ehat_sv = gate * e_vs, gate.T * e_sv
        graph = 0.5 * (ehat_vs + ehat_sv.T)
        return dict(
            graph=graph, pf_vv=pf_vv, pf_ss=pf_ss, e_v=e_v, e_s=e_s,
            f_k=f_k, f_r=f_r, ehat_v=ehat_v, ehat_s=ehat_s,
            l_v=l_v, l_s=l_s, pe_vv=pe_vv, pe_ss=pe_ss,
            p_vv=p_vv, p_ss=p_ss, p_vs=p_vs, p_sv=p_sv,
            e_vs=e_vs, e_sv=e_sv, phi=phi, f_b=f_b,
            reinforce=reinforce, ehat_vs=ehat_vs, ehat_sv=ehat_sv,
        )


# BraTop model

class BraTop(nn.Module):
    def __init__(
        self, num_voxels: int, n_references: int, image_dim: int, text_dim: int,
        output_dim: int = 512, visual_dim: int = 512, semantic_dim: int = 512,
        encoder_config: dict | None = None, graph_config: dict | None = None,
        target_trainable: bool = True,
    ) -> None:
        super().__init__()
        dims = dict(image_dim=image_dim, text_dim=text_dim, output_dim=output_dim,
                    visual_dim=visual_dim, semantic_dim=semantic_dim)
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in dims.values()):
            raise ValueError("feature dimensions must be positive integers")
        self.config = dict(
            num_voxels=num_voxels, n_references=n_references, **dims,
            encoder_config=dict(encoder_config or {}), graph_config=dict(graph_config or {}),
            target_trainable=target_trainable,
        )
        self.n_references = n_references
        self.output_dim = output_dim
        self.image_dim, self.text_dim = image_dim, text_dim
        self.encoder = BrainEncoder(num_voxels, **(encoder_config or {}))
        # Project brain branches and teacher targets into the matching space.
        self.visual_head = nn.Linear(self.encoder.embed_dim, visual_dim)
        self.semantic_head = nn.Linear(self.encoder.embed_dim, semantic_dim)
        self.visual_contrastive = nn.Identity() if visual_dim == output_dim else nn.Linear(visual_dim, output_dim)
        self.semantic_contrastive = nn.Identity() if semantic_dim == output_dim else nn.Linear(semantic_dim, output_dim)
        self.q_v = nn.Linear(image_dim, output_dim)
        self.q_s = nn.Linear(text_dim, output_dim)
        for parameter in (*self.q_v.parameters(), *self.q_s.parameters()):
            parameter.requires_grad_(target_trainable)
        self.topology = TopologyGraph(n_references, **(graph_config or {}))
        self.g = nn.Linear(n_references, output_dim)

    def encode_brain(self, fmri: Tensor) -> tuple[Tensor, Tensor]:
        encoded = self.encoder(fmri)
        return self.visual_head(encoded), self.semantic_head(encoded)

    def map_targets(self, image_features: Tensor, text_features: Tensor) -> tuple[Tensor, Tensor]:
        validate_matrix(image_features, "image_features", self.image_dim)
        validate_matrix(text_features, "text_features", self.text_dim)
        if image_features.shape[0] != text_features.shape[0]:
            raise ValueError("image and text targets must have the same ordered samples")
        return self.q_v(image_features), self.q_s(text_features)

    def candidate_embeddings(self, features: Tensor, mode: str = "visual") -> Tensor:
        if mode == "visual":
            validate_matrix(features, "candidate image features", self.image_dim)
            return self.q_v(features)
        if mode == "semantic":
            validate_matrix(features, "candidate text features", self.text_dim)
            return self.q_s(features)
        raise ValueError("mode must be 'visual' or 'semantic'")

    def _predict_features(self, k: Tensor, r: Tensor, reference: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        if not all(key in reference for key in ("k", "r", "graph")):
            raise ValueError("reference state must include k, r, and graph")
        graph = reference["graph"]
        if graph.shape != (self.n_references, self.n_references):
            raise ValueError("reference graph shape does not match the model")
        if reference["k"].shape[0] != self.n_references or reference["r"].shape[0] != self.n_references:
            raise ValueError("reference feature count does not match the model")
        weights = (0.5 * (cosine_rows(k, reference["k"]) + cosine_rows(r, reference["r"]))).softmax(dim=-1)
        return self.g(weights @ graph), weights

    def build_reference(self, reference_fmri: Tensor) -> dict[str, Tensor]:
        """Encode the full reference bank and construct its graph.
        
        Training retains gradients. Inference caches this state under no_grad while
        preserving the reference sample order."""
        if reference_fmri.shape[0] != self.n_references:
            raise ValueError("reference_fmri must preserve the full reference dictionary")
        k, r = self.encode_brain(reference_fmri)
        reference = dict(k=k, r=r, **self.topology(k, r))
        # Eq. 16--17 are evaluated in this same ordered reference coordinate set.
        reference["h"], reference["query_weights"] = self._predict_features(k, r, reference)
        return reference

    def predict(self, fmri: Tensor, reference_state: Mapping[str, Tensor]) -> Tensor:
        k, r = self.encode_brain(fmri)
        return self._predict_features(k, r, reference_state)[0]

    def forward(self, fmri: Tensor, reference_fmri: Tensor) -> dict:
        reference = self.build_reference(reference_fmri)
        k, r = self.encode_brain(fmri)
        h, weights = self._predict_features(k, r, reference)
        return dict(h=h, k=k, r=r, reference=reference, query_weights=weights)


# Masked voxel pretraining

class MaskedVoxelAutoencoder(nn.Module):
    def __init__(
        self, num_voxels: int, encoder_config: dict | None = None,
        decoder_dim: int = 256, decoder_depth: int = 2,
        decoder_heads: int = 8, mask_ratio: float = 0.9,
    ) -> None:
        super().__init__()
        if not 0 < mask_ratio < 1:
            raise ValueError("mask_ratio must be strictly between zero and one")
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 1
               for v in (decoder_dim, decoder_depth, decoder_heads)):
            raise ValueError("decoder dimensions, depth, and heads must be positive integers")
        if decoder_dim % decoder_heads:
            raise ValueError("decoder_dim must be divisible by decoder_heads")
        self.encoder = BrainEncoder(num_voxels, **(encoder_config or {}))
        if self.encoder.num_patches < 2:
            raise ValueError("MAE needs at least two patches: one visible and one masked")
        self.mask_ratio = float(mask_ratio)
        self.config = dict(num_voxels=num_voxels, encoder_config=dict(encoder_config or {}),
                           decoder_dim=decoder_dim, decoder_depth=decoder_depth,
                           decoder_heads=decoder_heads, mask_ratio=mask_ratio)
        self.encoder_to_decoder = nn.Linear(self.encoder.embed_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.encoder.num_patches + 1, decoder_dim))
        decoder_layer = nn.TransformerEncoderLayer(
            decoder_dim, decoder_heads, dim_feedforward=4 * decoder_dim,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(
            decoder_layer, decoder_depth, norm=nn.LayerNorm(decoder_dim),
            enable_nested_tensor=False,
        )
        self.reconstruction = nn.Linear(decoder_dim, self.encoder.patch_size)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        for block in self.decoder.layers:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.xavier_uniform_(block.self_attn.out_proj.weight)
            nn.init.xavier_uniform_(block.linear1.weight)
            nn.init.xavier_uniform_(block.linear2.weight)

    def forward(self, x: Tensor, generator: torch.Generator | None = None) -> dict[str, Tensor]:
        target = self.encoder.patchify(x)
        tokens = self.encoder.patch_projection(target)
        batch, count, _ = tokens.shape
        # Avoid 20 * (1 - .9) becoming 1.9999999999999996 and losing a token.
        visible_count = max(1, min(count - 1, math.floor(count * (1.0 - self.mask_ratio) + 1e-9)))
        random_device = x.device if generator is None else generator.device
        noise = torch.rand(batch, count, generator=generator, device=random_device).to(x.device)
        visible_indices = noise.argsort(dim=1, stable=True)[:, :visible_count]
        visible_tokens = tokens.gather(1, visible_indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
        encoded = self.encoder.encode_tokens(visible_tokens, visible_indices)
        projected = self.encoder_to_decoder(encoded)
        full_tokens = self.mask_token.expand(batch, count, -1).clone().scatter(
            1, visible_indices.unsqueeze(-1).expand(-1, -1, projected.shape[-1]), projected[:, 1:]
        )
        restored = torch.cat((projected[:, :1], full_tokens), dim=1) + self.decoder_pos_embed
        patch_prediction = self.reconstruction(self.decoder(restored)[:, 1:])
        mask = torch.ones(batch, count, dtype=torch.bool, device=x.device)
        mask.scatter_(1, visible_indices, False)
        masked_valid = mask.unsqueeze(-1) & self.encoder.valid_voxels.unsqueeze(0)
        loss = (patch_prediction - target).square()[masked_valid].mean()
        prediction = patch_prediction.flatten(1)[:, :self.encoder.num_voxels]
        return dict(loss=loss, prediction=prediction, mask=mask,
                    patch_prediction=patch_prediction, visible_indices=visible_indices)


def transfer_encoder(source_encoder: BrainEncoder, target_encoder: BrainEncoder) -> dict:
    """Copy encoder parameters and interpolate patch positions when lengths differ.
    
    The decoder is excluded. Position interpolation changes sequence length;
    functional alignment and voxel ordering are handled separately."""
    if not isinstance(source_encoder, BrainEncoder) or not isinstance(target_encoder, BrainEncoder):
        raise TypeError("transfer_encoder requires two BrainEncoder instances")
    for key in ("patch_size", "embed_dim", "depth", "num_heads", "mlp_dim"):
        if source_encoder.config[key] != target_encoder.config[key]:
            raise ValueError(f"incompatible encoder architecture: {key}")
    source, target = source_encoder.state_dict(), target_encoder.state_dict()
    if set(source) != set(target):
        raise ValueError("source and target encoder parameter names differ")
    transferred, interpolated, result = [], [], {}
    for name, value in source.items():
        if name == "pos_embed" and value.shape != target[name].shape:
            patch_positions = F.interpolate(
                value[:, 1:].transpose(1, 2), size=target_encoder.num_patches,
                mode="linear", align_corners=False,
            ).transpose(1, 2)
            result[name] = torch.cat((value[:, :1], patch_positions), dim=1)
            interpolated.append(name)
        else:
            if value.shape != target[name].shape:
                raise ValueError(f"incompatible encoder parameter: {name}")
            result[name] = value.detach().clone()
            transferred.append(name)
    target_encoder.load_state_dict(result, strict=True)
    return dict(transferred=transferred, interpolated=interpolated,
                source_num_voxels=source_encoder.num_voxels,
                target_num_voxels=target_encoder.num_voxels,
                decoder_transferred=False)


# Learning objectives

def _square_reduction(x: Tensor, reduction: str) -> Tensor:
    if reduction == "sum":
        return x.square().sum()
    if reduction == "mean":
        return x.square().mean()
    raise ValueError("topology_reduction must be 'sum' or the explicit 'mean' variant")


def symmetric_contrastive(brain: Tensor, target: Tensor, temperature: float) -> Tensor:
    if brain.shape[0] != target.shape[0]:
        raise ValueError("contrastive samples and targets must be paired")
    logits = cosine_rows(brain, target) / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def bra_top_loss(
    model, output: dict, image_features: Tensor, text_features: Tensor,
    reference_image_features: Tensor, reference_text_features: Tensor, config: dict,
) -> dict[str, Tensor]:
    """Combine contrastive, object, intra-branch, and inter-branch objectives.
    
    Both topology terms use the full ordered reference set. Object distances are
    unsquared L2 norms; topology distances use squared Frobenius sums by default.
    Contrastive positives follow the paired sample diagonal."""
    parameters = dict(eta=0.3, tau=1.5, xi=0.4, rho=1.0,
                      lambda_intra=0.6, lambda_inter=0.4, temperature=0.07)
    for key in parameters:
        parameters[key] = float(config.get(key, parameters[key]))
        if not math.isfinite(parameters[key]):
            raise ValueError(f"{key} must be finite")
    if parameters["temperature"] <= 0:
        raise ValueError("temperature must be positive")
    if any(parameters[k] < 0 for k in ("eta", "xi", "lambda_intra", "lambda_inter")):
        raise ValueError("loss weights must be nonnegative")
    reduction = config.get("topology_reduction", "sum")
    sq = lambda x: _square_reduction(x, reduction)
    xv, xs = model.map_targets(image_features, text_features)
    h, k, r, reference = (output[key] for key in ("h", "k", "r", "reference"))
    if h.shape != xv.shape or h.shape != xs.shape:
        raise ValueError("query embeddings and matched targets must have identical shapes")
    rv, rs = model.map_targets(reference_image_features, reference_text_features)
    if rv.shape[0] != model.n_references:
        raise ValueError("reference targets must preserve full ordered reference membership")
    contrastive = (
        symmetric_contrastive(model.visual_contrastive(k), xv, parameters["temperature"])
        + symmetric_contrastive(model.semantic_contrastive(r), xs, parameters["temperature"])
    )
    object_loss = ((xv - h).norm(p=2, dim=-1) + (xs - h).norm(p=2, dim=-1)).mean()
    pt_vv, pt_ss = cosine_rows(rv, rv), cosine_rows(rs, rs)
    intra = parameters["eta"] * (
        sq(parameters["tau"] * reference["p_vv"] - pt_vv)
        + sq(parameters["tau"] * reference["p_ss"] - pt_ss)
    )
    h_ref = reference.get("h")
    if h_ref is None:
        h_ref = model._predict_features(reference["k"], reference["r"], reference)[0]
    if h_ref.shape != rv.shape:
        raise ValueError("reference predictions and reference targets are not aligned")
    p = cosine_rows(h_ref, h_ref)
    pt_vs = cosine_rows(rv, rs)
    pt_sv = pt_vs.T
    target_asymmetry = sq(pt_vs - pt_sv)
    inter = (
        target_asymmetry + sq(p - pt_sv) + sq(p - pt_vs)
        + parameters["xi"] * (
            sq(p - parameters["rho"] * pt_ss) + sq(p - parameters["rho"] * pt_vv)
        )
    )
    total = (contrastive + object_loss + parameters["lambda_intra"] * intra
             + parameters["lambda_inter"] * inter)
    return dict(total=total, contrastive=contrastive, object=object_loss,
                intra=intra, inter=inter, target_asymmetry=target_asymmetry)
