# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Decoder for SgTrack, modified from DETR transformer class.
"""

import copy
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor
import torch.nn as nn
from collections import deque


class DecoderEmbeddings(nn.Module):
    def __init__(self, vocab_size, hidden_dim, max_position_embeddings, dropout):
        super().__init__()
        self.word_embeddings = nn.Embedding(
            vocab_size, hidden_dim)
        self.position_embeddings = nn.Embedding(
            max_position_embeddings, hidden_dim
        )

        self.LayerNorm = torch.nn.LayerNorm(
            hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        input_embeds = self.word_embeddings(x)
        embeddings = input_embeds

        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)

        return embeddings

class FeatureReconstructor(nn.Module):
    """
    基于滑动窗口平均的特征重构模块（FRM）。
    通过利用前 T 帧的搜索图像特征进行特征恢复，以增强目标的时间一致性。
    """
    def __init__(self, d_model, history_size=5, alpha=0.5):
        """
        d_model: 特征维度
        history_size: 滑动窗口 T，即存储的历史帧数量
        alpha: 历史特征的权重（0~1），alpha 越大，历史信息影响越大
        """
        super().__init__()
        self.d_model = d_model
        self.history_size = history_size
        self.alpha = alpha

        # 用于存储历史搜索图像特征的缓冲区（FIFO 队列）   
        self.history_buffer = deque(maxlen=history_size)

        # 线性投影层
        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

        # 特征恢复网络（局部特征增强）
        self.refine = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model),
            nn.ReLU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model),
            nn.ReLU()
        )

    def forward(self, x):
        """
        x: (N, B, C) - 当前帧的搜索图像特征（已经被掩码）
        Returns: (N, B, C) - 经过重构的特征
        """
        N, B, C = x.shape  # N=序列长度, B=批次大小, C=特征维度

        # 计算历史特征均值       
        if len(self.history_buffer) > 0:
            hist_features = torch.stack(list(self.history_buffer), dim=0).mean(dim=0)  # (N, B, C)
        else:
            hist_features = torch.zeros_like(x)  # 如果没有历史信息，则初始化为 0

        # 计算融合后的特征
        x_fused = x + self.alpha * hist_features  # 结合历史信息

        # 更新历史缓冲区（先进先出 FIFO）
        self.history_buffer.append(x.detach())  # 只存储 `x` 的梯度分离版本，防止梯度传播到过去

       # 线性投影 + 归一化
        x_fused = self.proj(x_fused)
        x_fused = self.norm(x_fused)

        # 调整数据格式 (B, C, N) 以适配卷积
        x_fused = x_fused.permute(1, 2, 0)
        x_fused = self.refine(x_fused)  # 局部特征恢复
        x_fused = x_fused.permute(2, 0, 1)  # 变回 (N, B, C)

        return x_fused


class SgTrackDecoder(nn.Module):

    def __init__(self, d_model=512, nhead=8,
                 num_decoder_layers=6, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False,
                 return_intermediate_dec=False, bins=1000, num_frames=9,history_size=5, alpha=0.5):
        super().__init__()
        self.bins = bins
        self.num_frames = num_frames
        self.num_coordinates = 4 # [x,y,w,h]
        max_position_embeddings = (self.num_coordinates+1) * num_frames
        self.embedding = DecoderEmbeddings(bins+2, d_model, max_position_embeddings, dropout)

        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(d_model)
        self.body = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm,
                                          return_intermediate=return_intermediate_dec)

        # self.reconstruction_layer = nn.Linear(d_model, d_model)
        # self.prev_memory = None  # 初始为空，推理时动态填充  
         
        # self.feature_reconstructor = FeatureReconstructor(d_model,history_size, alpha)
        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, pos_embed, seq):
        # flatten NxCxHxW to HWxNxC
        n, bs, c = src.shape
        tgt = self.embedding(seq).permute(1, 0, 2)

        query_embed = self.embedding.position_embeddings.weight.unsqueeze(1)
        query_embed = query_embed.repeat(1, bs, 1)

        memory = src
 
        # memory = self.feature_reconstructor(src)
        # 进行时间感知重构，使 memory 更稳定       
        # memory = self.temporal_feature_reconstruction(memory)

        tgt_mask = generate_square_subsequent_mask(len(tgt)).to(tgt.device) #generate the causal mask

        hs = self.body(tgt, memory, pos=pos_embed, query_pos=query_embed[:len(tgt)],
                       tgt_mask=tgt_mask, memory_mask=None)

        return hs.transpose(1, 2)

    def temporal_feature_reconstruction(self, memory):
        """
        对 memory 进行时间特征重构，确保搜索图像的目标特征在时间维度上的一致性
        memory: 编码器提取的搜索图像特征 (N, B, C)
        """
        # residual = self.reconstruction_layer(memory - self.prev_memory)  # 计算特征修正项
        # self.prev_memory = memory.detach()  # 更新 prev_memory
        # return memory + residual  # 进行特征修正
        if self.prev_memory is None or self.prev_memory.shape != memory.shape:
            self.prev_memory = memory.detach()  # 初始化或维度不匹配，直接赋值
            return memory  # 第一帧或尺寸不一致，不做修正
        residual = self.reconstruction_layer(memory - self.prev_memory)
        self.prev_memory = memory.detach()
        return memory + residual


    def inference(self, src, pos_embed, seq, vocab_embed,
                  window, seq_format):
        # flatten NxCxHxW to HWxNxC
        n, bs, c = src.shape #256,1,256
        memory=src
        # if self.prev_memory is None or self.prev_memory.shape != memory.shape:
        #     self.prev_memory = memory.detach()  # 第一次或尺寸不一致时，仅记录不修正
        # else:
        #     memory = self.temporal_feature_reconstruction(memory)
        
        confidence_list = []
     
        
        box_pos = [0, 1, 2, 3] # the position of bounding box
        center_pos = [0, 1]  # the position of x_center and y_center
        if seq_format == 'whxy':
            center_pos = [2, 3]

        for i in range(4): # only cycle 4 times, because we do not need to predict the end token during inference
            tgt = self.embedding(seq).permute(1, 0, 2)
            query_embed = self.embedding.position_embeddings.weight.unsqueeze(1)
            query_embed = query_embed.repeat(1, bs, 1)
            tgt_mask = generate_square_subsequent_mask(len(tgt)).to(tgt.device)

            hs,attn_weights_list = self.body(tgt, memory, pos=pos_embed[:len(memory)], query_pos=query_embed[:len(tgt)],
                               tgt_mask=tgt_mask,memory_mask=None)
            # print("attn_weights_list[-1].shape:", attn_weights_list[-1].shape)

            # embedding --> likelihood
            out = vocab_embed(hs.transpose(1, 2)[-1, :, -1, :])
            out = out.softmax(-1)

            if i in box_pos:
                out = out[:, :self.bins] # only include the coordinate values' confidence

            if ((i in center_pos) and (window!=None)):
                out = out * window # window penalty
 
          
            confidence, token_generated = out.topk(dim=-1, k=1)
            seq = torch.cat([seq, token_generated], dim=-1)
            confidence_list.append(confidence)

            if i == 3:
                last_layer_attn = attn_weights_list[-1]      # (bs, heads, tgt_len, src_len)
                # print("last_layer_attn.shape:", last_layer_attn.shape)

                attn_map = last_layer_attn[0].mean(0)  
        

        out_dict = {}
        out_dict['pred_boxes'] = seq[:, -self.num_coordinates:] # Discard the START token, only get the bounding box
        out_dict['confidence'] = torch.cat(confidence_list, dim=-1)[:, :]
        out_dict['attn_map'] = attn_map.detach().cpu()
        return out_dict




def generate_square_subsequent_mask(sz):
    r"""Generate a square mask for the sequence. The masked positions are filled with float('-inf').
        Unmasked positions are filled with float(0.0).
    """

    #each token only can see tokens before them
    mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float(
        '-inf')).masked_fill(mask == 1, float(0.0))
    return mask

class TransformerDecoder(nn.Module):

    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        output = tgt

        intermediate = []
        attn_weights_list = []
        for layer in self.layers:
            output,attn_weights = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)
            attn_weights_list.append(attn_weights)
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate),attn_weights_list

        return output.unsqueeze(0),attn_weights_list


class TransformerDecoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
                     tgt_mask: Optional[Tensor] = None,
                     memory_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2,attn_weights = self.multihead_attn(self.with_pos_embed(tgt, query_pos),
                                   self.with_pos_embed(memory, pos),
                                   memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)

        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)

        return tgt,attn_weights

    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2,attn_weights = self.multihead_attn(self.with_pos_embed(tgt2, query_pos),
                                   self.with_pos_embed(memory, pos),
                                   memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt,attn_weights

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def build_decoder(cfg):
    return SgTrackDecoder(
        d_model=cfg.MODEL.HIDDEN_DIM,
        dropout=cfg.MODEL.DECODER.DROPOUT,
        nhead=cfg.MODEL.DECODER.NHEADS,
        dim_feedforward=cfg.MODEL.DECODER.DIM_FEEDFORWARD,
        num_decoder_layers=cfg.MODEL.DECODER.DEC_LAYERS,
        normalize_before=cfg.MODEL.DECODER.PRE_NORM,
        return_intermediate_dec=False,
        bins=cfg.MODEL.BINS,
        num_frames=cfg.DATA.SEARCH.NUMBER
    )


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
