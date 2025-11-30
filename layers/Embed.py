import torch
import torch.nn as nn
from einops import rearrange

def pixel_unshuffle(x, r):
    return rearrange(x, 'b c (r t) -> b c t r', r=r)

def pixel_shuffle(x, r):
    return rearrange(x, 'b c t r -> b c (r t)', r=r)


class DataEmbedding(nn.Module):
    def __init__(self, ts_dim, d_model, dropout=0.1):
        super(DataEmbedding, self).__init__()

        self.linear = nn.Linear(ts_dim, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark=None):
        # x: [Batch, Time Steps, Time Series Features]
        batch, ts_len, ts_dim = x.shape

        # Apply the linear transformation to each time step's feature
        x_embed = self.linear(x)  

        # Apply dropout and return the result
        return self.dropout(x_embed)


class DataEmbedding_inverted(nn.Module):
    def __init__(self, c_in, d_model, r1, r2, embed_type='fixed', freq='h', dropout=0.1, use_PIDE=False):
        super(DataEmbedding_inverted, self).__init__()
        self.r1 = r1
        self.r2 = r2
        self.d_model = d_model
        self.c_in = c_in
        self.use_PIDE = use_PIDE
        if self.use_PIDE:
            self.value_embedding1 = nn.Linear(self.r1, int(self.d_model / int(self.c_in / self.r1)))
            self.value_embedding2 = nn.Linear(self.r2, int(self.d_model / int(self.c_in / self.r2)))
        else:
            self.value_embedding = nn.Linear(c_in, d_model)
        self.refine = nn.Sequential(
            nn.GELU(),
            nn.Linear((self.use_PIDE + 1) * self.d_model, self.d_model),
            )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        if self.use_PIDE:
            x1 = pixel_unshuffle(x, r=self.r1) ##
            x2 = pixel_unshuffle(x, r=self.r2) ##
        # x: [Batch Variate Time]
        if x_mark is None:
            if self.use_PIDE:
                x1 = self.value_embedding1(x1) ## 
                x2 = self.value_embedding2(x2) ## 
            else:
                # the potential to take covariates (e.g. timestamps) as tokens
                x = self.value_embedding(x) 
        else:
            if self.use_PIDE:
                x_mark1 = pixel_unshuffle(x_mark.permute(0, 2, 1), r=self.r1) ##
                x_mark2 = pixel_unshuffle(x_mark.permute(0, 2, 1), r=self.r2) ##
                x1 = self.value_embedding1(torch.cat([x1, x_mark1], 1)) ## 
                x2 = self.value_embedding2(torch.cat([x2, x_mark2], 1)) ## 
            else:
                # the potential to take covariates (e.g. timestamps) as tokens
                x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], 1)) 
        if self.use_PIDE:
            x1 = pixel_shuffle(x1, r=int(self.d_model / int(self.c_in / self.r1))) ##
            x2 = pixel_shuffle(x2, r=int(self.d_model / int(self.c_in / self.r2))) ##
            x = self.refine(torch.cat([x1, x2], dim=-1))
        # x: [Batch Variate d_model]
        return self.dropout(x) ##


class DataEmbedding_Patch(nn.Module):
    def __init__(self, c_in, d_model, r1, r2, seq_len, embed_type='fixed', freq='h', dropout=0.1, use_PIDE=True):
        super(DataEmbedding_Patch, self).__init__()
        self.r1 = r1
        self.r2 = r2
        self.d_model = d_model
        self.seq_len = seq_len
        self.c_in = c_in
        self.use_PIDE = use_PIDE
        if self.use_PIDE:
            self.value_embedding1 = nn.Linear(self.r1, int(self.d_model / int(self.seq_len / self.r1)))
            self.value_embedding2 = nn.Linear(self.r2, int(self.d_model / int(self.seq_len / self.r2)))
        else:
            self.value_embedding = nn.Linear(c_in, d_model)
        self.refine = nn.Sequential(
            nn.GELU(),
            nn.Linear((self.use_PIDE + 1) * self.d_model, self.seq_len),
            )

    def forward(self, x, x_mark):
        x1 = pixel_unshuffle(x, r=self.r1)
        x2 = pixel_unshuffle(x, r=self.r2)
        x1 = self.value_embedding1(x1)
        x2 = self.value_embedding2(x2)
        x1 = pixel_shuffle(x1, r=int(self.d_model / int(self.seq_len / self.r1)))
        x2 = pixel_shuffle(x2, r=int(self.d_model / int(self.seq_len / self.r2)))
        x = self.refine(torch.cat([x1, x2], dim=-1))
        return x