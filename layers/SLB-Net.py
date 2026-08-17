import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip
import copy
from pathlib import Path
from torchvision.ops import generalized_box_iou
from scipy.optimize import linear_sum_assignment

from experiment import torch_load


def box_cxcywh_to_xyxy(x):
    """Convert boxes from center-size to corner coordinates."""
    cx, cy, w, h = x.unbind(-1)
    b = [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]
    return torch.stack(b, dim=-1)

def _get_src_permutation_idx(indices):
    batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
    src_idx = torch.cat([src for (src, _) in indices])
    return batch_idx, src_idx

def compute_grounding_loss(pred_boxes, gt_boxes_list, matcher, bbox_loss_coef, giou_loss_coef):
    outputs = {"pred_boxes": pred_boxes}
    
    if torch.is_tensor(gt_boxes_list):
        gt_list_2d = [b.view(-1, 4) for b in gt_boxes_list]
    else:
        gt_list_2d = [b.view(-1, 4) for b in gt_boxes_list]

    indices = matcher(outputs, gt_list_2d) 
    src_idx = _get_src_permutation_idx(indices)
    
    src_boxes = pred_boxes[src_idx]
    target_boxes = torch.cat([t[i] for t, (_, i) in zip(gt_list_2d, indices)], dim=0)
    
    if len(target_boxes) == 0:
        return torch.tensor(0.0, device=pred_boxes.device, requires_grad=True)
        
    # L1 is summed over box coordinates and averaged over matched boxes.
    loss_bbox = (src_boxes - target_boxes).abs().sum(dim=-1).mean()
    
    src_boxes_xyxy = box_cxcywh_to_xyxy(src_boxes)
    target_boxes_xyxy = box_cxcywh_to_xyxy(target_boxes)
    loss_giou = 1 - torch.diag(generalized_box_iou(src_boxes_xyxy, target_boxes_xyxy))

    return bbox_loss_coef * loss_bbox + giou_loss_coef * loss_giou.mean()

class FeatureEnhancerLayer(nn.Module):
    """Bidirectional cross-attention feature enhancement block."""
    def __init__(self, d_model, nhead=8, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.cross_attn1 = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn2 = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, query, img_feats, text_feats, text_mask=None):
        q1 = self.norm1(query)
        query = query + self.cross_attn1(q1, img_feats, img_feats)[0]

        q2 = self.norm2(query)
        key_pad_mask = (text_mask == 0.0).bool() if text_mask is not None else None
        
        query = query + self.cross_attn2(q2, text_feats, text_feats, key_padding_mask=key_pad_mask)[0]
        
        query = query + self.ffn(self.norm3(query))
        
        return query

class GroundingHead(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Linear(input_dim // 2, 4), 
            nn.Sigmoid() 
        )

    def forward(self, x):
        # x: [B, num_queries, dim] -> [B, num_queries, 4]
        return self.mlp(x)

class HungarianMatcher(nn.Module):
    def __init__(self, cost_bbox=5.0, cost_giou=2.0):
        super().__init__()
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou

    @torch.no_grad()
    def forward(self, outputs, targets):
        bs, num_queries = outputs["pred_boxes"].shape[:2]
        
        # Use 2-D float32 boxes to keep AMP-compatible cost computation.
        out_bbox = outputs["pred_boxes"].reshape(-1, 4).float()
        
        targets_2d = [t.view(-1, 4) for t in targets]
        tgt_bbox = torch.cat(targets_2d, dim=0).float()
        lengths = [t.shape[0] for t in targets_2d] 
        
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
        
        out_bbox_xyxy = box_cxcywh_to_xyxy(out_bbox)
        tgt_bbox_xyxy = box_cxcywh_to_xyxy(tgt_bbox)
        cost_giou = -generalized_box_iou(out_bbox_xyxy, tgt_bbox_xyxy)
        
        C = self.cost_bbox * cost_bbox + self.cost_giou * cost_giou
        C = C.view(bs, num_queries, -1)

        indices = []
        current_target_idx = 0
        for i, length in enumerate(lengths):
            if length == 0:
                indices.append((torch.empty(0, dtype=torch.int64, device=C.device), 
                                torch.empty(0, dtype=torch.int64, device=C.device)))
                continue
            C_i = C[i, :, current_target_idx : current_target_idx + length]
            row_ind, col_ind = linear_sum_assignment(C_i.cpu())
            indices.append((torch.as_tensor(row_ind, dtype=torch.int64, device=C.device), 
                            torch.as_tensor(col_ind, dtype=torch.int64, device=C.device)))
            current_target_idx += length
        return indices

class BaseModel(nn.Module):
    def __init__(self, opt=None):
        super(BaseModel, self).__init__()
        opt = {} if opt is None else opt
        
        print("Loading CLIP...")
        clip_model = opt.get("open_clip_model", "ViT-B-32")
        clip_pretrained = opt.get("open_clip_pretrained", "openai")
        self.clip, _, _ = open_clip.create_model_and_transforms(
            clip_model, pretrained=clip_pretrained
        )
        pretrained_checkpoint = opt.get("pretrained_checkpoint")
        if pretrained_checkpoint:
            checkpoint_path = Path(pretrained_checkpoint).expanduser()
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Configured model.pretrained_checkpoint not found: {checkpoint_path}"
                )
            checkpoint = torch_load(checkpoint_path, map_location="cpu")
            state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
            self.clip.load_state_dict(state_dict, strict=True)
            print(f"Loaded CLIP checkpoint: {checkpoint_path}")

        for param in self.clip.parameters():
            param.requires_grad = False
        
        for param in self.clip.visual.transformer.resblocks[-3:].parameters():
            param.requires_grad = True
            
        for param in self.clip.transformer.resblocks[-3:].parameters():
            param.requires_grad = True

        self.clip.visual.ln_post.requires_grad_(True)
        self.clip.ln_final.requires_grad_(True)
        if self.clip.text_projection is not None:
            self.clip.text_projection.requires_grad_(True)
        
        self.embed_dim = self.clip.visual.output_dim  
        
        if self.clip.visual.proj is not None:
             self.visual_proj = nn.Parameter(self.clip.visual.proj.detach().clone())
        else:
             self.visual_proj = None

        self.num_queries = opt.get('num_queries', 10)
        query_selection_opt = opt.get('query_selection', {})
        self.token_score_fusion = query_selection_opt.get(
            'score_fusion',
            opt.get('token_score_fusion', 'max')
        )
        self.token_score_fusion = str(self.token_score_fusion).lower()
        self.ot_lambda = float(
            query_selection_opt.get(
                'ot_lambda',
                query_selection_opt.get(
                    'smoothing_lambda', query_selection_opt.get('epsilon', 0.05)
                ),
            )
        )
        self.sinkhorn_iterations = int(
            query_selection_opt.get('sinkhorn_iterations', 50)
        )
        if not math.isfinite(self.ot_lambda) or self.ot_lambda <= 0:
            raise ValueError(
                f"model.query_selection.ot_lambda must be finite and positive, "
                f"got {self.ot_lambda}"
            )
        if self.sinkhorn_iterations <= 0:
            raise ValueError(
                "model.query_selection.sinkhorn_iterations must be positive"
            )
        valid_fusions = {
            'max',
            'add', 'sum',
            'mul', 'multiply', 'product',
            'attn', 'attention', 'sim', 'similarity',
            'ot', 'optimal_transport',
        }
        if self.token_score_fusion not in valid_fusions:
            raise ValueError(
                f"Unsupported token score fusion: {self.token_score_fusion}. "
                f"Choose from {sorted(valid_fusions)}."
            )
        self.feature_enhancer = FeatureEnhancerLayer(self.embed_dim, dropout=0.1)
        self.grounding_head = GroundingHead(self.embed_dim)        

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim, 
            nhead=8, 
            dim_feedforward=2048, 
            dropout=0.1, 
            batch_first=True
        )
        self.query_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.local_to_global_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim)
        )
        self.fusion_gate = nn.Parameter(torch.tensor([0.01]))
        self.bbox_loss_coef = opt.get('bbox_loss_coef', 5.0)
        self.giou_loss_coef = opt.get('giou_loss_coef', 2.0)

        self.matcher = HungarianMatcher(cost_bbox=self.bbox_loss_coef, cost_giou=self.giou_loss_coef)

        self.Eiters = 0

    def clip_forward_spatial(self, img):
        image_features = self.clip.visual.conv1(img).float() 
        image_features = image_features.reshape(image_features.shape[0], image_features.shape[1], -1)
        image_features = image_features.permute(0, 2, 1) 
        cls_token = self.clip.visual.class_embedding.to(image_features.dtype)
        cls_token = cls_token.unsqueeze(0).expand(image_features.shape[0], 1, -1)
        image_features = torch.cat([cls_token, image_features], dim=1) 
        image_features = image_features + self.clip.visual.positional_embedding.to(image_features.dtype)
        image_features = self.clip.visual.ln_pre(image_features)
        image_features = self.clip.visual.transformer(image_features)
        image_features = self.clip.visual.ln_post(image_features)
        if self.visual_proj is not None:
            image_features = image_features @ self.visual_proj
        
        global_feat = image_features[:, 0, :]
        spatial_feat = image_features[:, 1:, :]
        return global_feat, spatial_feat

    def clip_forward_text(self, text):
        cast_dtype = self.clip.transformer.get_cast_dtype()
        seq_len = text.shape[1]
        text_features = self.clip.token_embedding(text).to(cast_dtype)
        attn_mask = self.clip.attn_mask
        text_features = text_features + self.clip.positional_embedding[:seq_len].to(cast_dtype)
        text_features = self.clip.transformer(text_features, attn_mask)
        text_features = self.clip.ln_final(text_features)
        
        if self.clip.text_projection is not None:
            text_features = text_features @ self.clip.text_projection
        
        global_feat = text_features[torch.arange(text_features.shape[0]), text.argmax(dim=-1)] 
        word_feat = text_features 
        return global_feat, word_feat

    def sinkhorn_knopp(self, cost_matrix, text_mask, epsilon=0.05, max_iter=50):
        """
        Log-domain Sinkhorn-Knopp solver for the optimal transport plan.
        cost_matrix: [B, N_img, L_txt]
        text_mask: [B, L_txt] with 1 for valid tokens and 0 for padding.
        """
        if cost_matrix.ndim != 3:
            raise ValueError(
                f"cost_matrix must have shape [B, N, M], got {cost_matrix.shape}"
            )
        epsilon = float(epsilon)
        max_iter = int(max_iter)
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError(f"Sinkhorn epsilon/lambda must be positive, got {epsilon}")
        if max_iter <= 0:
            raise ValueError("Sinkhorn max_iter must be positive")

        cost = cost_matrix.float()
        batch_size, image_tokens, text_tokens = cost.shape
        if text_mask is None:
            valid_text = torch.ones(
                batch_size, text_tokens, dtype=torch.bool, device=cost.device
            )
        else:
            if tuple(text_mask.shape) != (batch_size, text_tokens):
                raise ValueError(
                    f"text_mask must have shape {(batch_size, text_tokens)}, "
                    f"got {tuple(text_mask.shape)}"
                )
            valid_text = text_mask.to(device=cost.device).bool()
        valid_lengths = valid_text.sum(dim=1, keepdim=True)
        if torch.any(valid_lengths == 0):
            raise ValueError("Every sample must contain at least one valid text token")

        # Log-domain Sinkhorn avoids exp(-C/lambda) underflow when the smoothing
        # value is small.
        log_kernel = -cost / epsilon
        log_mu = torch.full(
            (batch_size, image_tokens),
            -math.log(image_tokens),
            dtype=cost.dtype,
            device=cost.device,
        )
        negative_infinity = torch.full_like(cost[:, 0, :], float('-inf'))
        log_nu = torch.where(
            valid_text,
            -torch.log(valid_lengths.to(cost.dtype)).expand(-1, text_tokens),
            negative_infinity,
        )
        log_u = torch.zeros_like(log_mu)
        log_v = log_nu.clone()
        for _ in range(max_iter):
            log_u = log_mu - torch.logsumexp(
                log_kernel + log_v.unsqueeze(1), dim=2
            )
            updated_log_v = log_nu - torch.logsumexp(
                log_kernel + log_u.unsqueeze(2), dim=1
            )
            log_v = torch.where(valid_text, updated_log_v, negative_infinity)

        log_plan = log_u.unsqueeze(2) + log_kernel + log_v.unsqueeze(1)
        plan = torch.exp(log_plan)
        return plan.masked_fill(~valid_text.unsqueeze(1), 0.0)

    def language_guided_query_selection_ot(
        self,
        image_feats,
        text_feats,
        text_mask,
        num_queries=30,
        epsilon=0.05,
        max_iter=50,
    ):
        """
        Select visual queries using fused cosine-similarity and OT scores.
        """
        bs, num_img_tokens, d = image_feats.shape
        actual_k = min(num_queries, num_img_tokens)
        
        img_norm = F.normalize(image_feats, dim=-1)
        txt_norm = F.normalize(text_feats, dim=-1)
        
        sim_matrix = torch.bmm(img_norm, txt_norm.transpose(1, 2))
        
        if text_mask is not None:
            mask = (text_mask == 0).unsqueeze(1)
            sim_matrix_masked = sim_matrix.masked_fill(mask, float('-inf'))
        else:
            sim_matrix_masked = sim_matrix
            
        sim_scores, _ = sim_matrix_masked.max(dim=-1)
        
        cost_matrix = 1.0 - sim_matrix 
        pi = self.sinkhorn_knopp(
            cost_matrix, text_mask, epsilon=epsilon, max_iter=max_iter
        )
        ot_scores, _ = pi.max(dim=-1)
        
        def min_max_norm(tensor):
            t_min = tensor.min(dim=-1, keepdim=True)[0]
            t_max = tensor.max(dim=-1, keepdim=True)[0]
            return (tensor - t_min) / (t_max - t_min + 1e-6)
            
        sim_scores_norm = min_max_norm(sim_scores)
        ot_scores_norm = min_max_norm(ot_scores)
        
        if self.token_score_fusion == 'max':
            fused_scores = torch.max(sim_scores_norm, ot_scores_norm)
        elif self.token_score_fusion in {'add', 'sum'}:
            fused_scores = sim_scores_norm + ot_scores_norm
        elif self.token_score_fusion in {'mul', 'multiply', 'product'}:
            fused_scores = sim_scores_norm * ot_scores_norm
        elif self.token_score_fusion in {'attn', 'attention', 'sim', 'similarity'}:
            fused_scores = sim_scores_norm
        elif self.token_score_fusion in {'ot', 'optimal_transport'}:
            fused_scores = ot_scores_norm
        else:
            raise RuntimeError(f"Unsupported token score fusion: {self.token_score_fusion}")
        
        _, topk_indices = torch.topk(fused_scores, k=actual_k, dim=1) 
        
        batch_indices = torch.arange(bs, device=image_feats.device).unsqueeze(1).expand(-1, actual_k)
        selected_queries = image_feats[batch_indices, topk_indices, :] 
        
        return selected_queries
    
    def forward(self, img, text, gt_boxes=None):
        v_global_ori, v_map = self.clip_forward_spatial(img)  
        t_global_ori, t_words = self.clip_forward_text(text)  

        seq_lens = text.argmax(dim=-1) 
        B, L = text.shape
        idx = torch.arange(L, device=text.device).unsqueeze(0).expand(B, L)
        text_mask = (idx <= seq_lens.unsqueeze(1)).float()

        top_k = self.language_guided_query_selection_ot(
            v_map,
            t_words,
            text_mask,
            num_queries=self.num_queries,
            epsilon=self.ot_lambda,
            max_iter=self.sinkhorn_iterations,
        )
        v_global_seq = v_global_ori.unsqueeze(1)
        transformer_input = torch.cat([v_global_seq, top_k], dim=1)
        transformer_output = self.query_transformer(transformer_input)
        
        v_fused = self.feature_enhancer(top_k, v_map, t_words, text_mask)
        new_v_global = transformer_output[:, 0, :]
        v_fused_detached = v_fused.detach() 
        attn_scores = torch.bmm(v_fused_detached, t_global_ori.unsqueeze(2)).squeeze(2)
        
        attn_weights = F.softmax(attn_scores / 0.1, dim=1) 
        
        v_local_pooled = torch.bmm(attn_weights.unsqueeze(1), v_fused_detached).squeeze(1)
        
        v_local_projected = self.local_to_global_proj(v_local_pooled)
        enhanced_v_global = new_v_global + self.fusion_gate * v_local_projected

        v_global_norm = F.normalize(enhanced_v_global, dim=-1)
        t_global_norm = F.normalize(t_global_ori, dim=-1)
        dual_sim = v_global_norm @ t_global_norm.T

        pred_boxes = self.grounding_head(v_fused) 

        if gt_boxes is not None:
            if torch.is_tensor(gt_boxes):
                valid_indices = list(range(len(gt_boxes)))
                valid_targets = list(gt_boxes)
            else:
                valid_indices = [
                    index for index, target in enumerate(gt_boxes) if target is not None
                ]
                valid_targets = [gt_boxes[index] for index in valid_indices]
            if valid_indices:
                loss_bbox_total = compute_grounding_loss(
                    pred_boxes=pred_boxes[valid_indices],
                    gt_boxes_list=valid_targets,
                    matcher=self.matcher,
                    bbox_loss_coef=self.bbox_loss_coef,
                    giou_loss_coef=self.giou_loss_coef
                )
            else:
                loss_bbox_total = pred_boxes.sum() * 0.0
            return dual_sim, loss_bbox_total
        else:
            return dual_sim, pred_boxes

def factory(opt, cuda=True, data_parallel=True):
    opt = copy.copy(opt or {})
    model = BaseModel(opt)

    if cuda and torch.cuda.is_available():
        if data_parallel and torch.cuda.device_count() > 1:
            model = nn.DataParallel(model).cuda()
        else:
            model = model.cuda()
    return model
