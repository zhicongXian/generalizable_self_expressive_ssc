import torch.nn as nn
import torch
from .feature_extractor import FeatureExtractor, FeatureExtractorTransformer, PositionVelocityFeatureExtractorTransformer, VelocityFeatureExtractorTransformer, FeatureExtractorTransformerWithResidualLayer
from .subspace_estimator import SubspaceEstimator, VelocitySubspaceEstimator, GeneralizedSubspaceEstimator
from torch_utils import *

class TrajectoryEmbeddingModel(nn.Module):
    def __init__(self, include_transformer_encdoder=False):
        super(TrajectoryEmbeddingModel, self).__init__()
        if include_transformer_encdoder:
            self.feature_extractor = FeatureExtractorTransformer()
        else:
            self.feature_extractor = FeatureExtractor()
        self.subspace_estimator = SubspaceEstimator()

    def forward(self, x, t):
        # x: (Batch, SeqLen, 2)
        # t: (Batch, SeqLen)

        x_permuted = x.permute(0, 2, 1)  # (Batch, 2, SeqLen) for Conv1d
        f = self.feature_extractor(x_permuted)

        B, h_t = self.subspace_estimator(f, t)

        return f, B, h_t

class VelocityTrajectoryEmbeddingModel(nn.Module):
    def __init__(self, include_transformer_encdoder=False):
        super(VelocityTrajectoryEmbeddingModel, self).__init__()
        # if include_transformer_encdoder:
        #     self.position_feature_extractor = FeatureExtractorTransformer()
        # else:
        #     self.position_feature_extractor = FeatureExtractor()
        self.subspace_estimator = SubspaceEstimator()

        self.feature_extractor = PositionVelocityFeatureExtractorTransformer()
        self._velocity_decoder = VelocitySubspaceEstimator()

    def forward(self, x, v, t):
        # x: (Batch, SeqLen, 2)
        # t: (Batch, SeqLen)


        x_permuted = x.permute(0, 2, 1)
        f_shared = self.feature_extractor(x_permuted, v)
        B, h_t = self.subspace_estimator(f_shared, t)
        B_v, h_t_v = self._velocity_decoder(f_shared, t[:,1:])

        return f_shared, B, h_t, B_v, h_t_v


class VelocityTrajectorySeparateEmbeddingModel(nn.Module):
    def __init__(self):
        super(VelocityTrajectorySeparateEmbeddingModel, self).__init__()

        self.subspace_estimator = SubspaceEstimator()

        self.feature_extractor = PositionVelocityFeatureExtractorTransformer()
        self._velocity_decoder = VelocitySubspaceEstimator()
        self.pos_extractor = FeatureExtractorTransformerWithResidualLayer(input_shape=128,conv_out_channels=128)
        self.vel_extractor = FeatureExtractorTransformerWithResidualLayer(input_shape=128,conv_out_channels=128)

    def forward(self, x, v, t):
        # x: (Batch, SeqLen, 2)
        # t: (Batch, SeqLen)


        x_permuted = x.permute(0, 2, 1)
        f_shared = self.feature_extractor(x_permuted, v)
        # f_shared_2 = f_shared.permute(0, 2, 1)
        f_p = self.pos_extractor(f_shared)
        f_v = self.vel_extractor(f_shared)
        B, h_t = self.subspace_estimator(f_p, t)
        B_v, h_t_v = self._velocity_decoder(f_v, t[:,1:])

        return f_shared, B, h_t, B_v, h_t_v

class VelocityTrajectoryCombinedEmbeddingModel(nn.Module):
    def __init__(self,dropout =0.3):
        super(VelocityTrajectoryCombinedEmbeddingModel, self).__init__()

        self.subspace_estimator = GeneralizedSubspaceEstimator(embedding_dimension=256, output_dim=10)

        self.feature_extractor = PositionVelocityFeatureExtractorTransformer(velocity_in_channels=3)
        # self._velocity_decoder = VelocitySubspaceEstimator()
        # self.pos_extractor = FeatureExtractorTransformerWithResidualLayer(input_shape=128,conv_out_channels=128)
        # self.vel_extractor = FeatureExtractorTransformerWithResidualLayer(input_shape=128,conv_out_channels=128)

        pos_decoder_layer = nn.TransformerDecoderLayer(
            d_model=256, nhead=8, batch_first=True
        )
        self.output_embedding = nn.LSTM(2, 128, num_layers=1, bias=True, bidirectional=True,batch_first=True,dropout=dropout)
        # self.output_embedding = nn.Sequential(
        #         nn.Conv1d(2, 64, kernel_size=1),
        #         nn.LeakyReLU(),
        #         nn.Conv1d(64, 128, kernel_size=1),
        #         nn.LeakyReLU(),
        #         nn.Conv1d(128, 256, kernel_size=1),
        #         nn.AdaptiveMaxPool1d(output_size=1)
        #         )#FeatureExtractorTransformerWithResidualLayer(include_transformer=False)#nn.Linear(2, 256) # nn.LSTM(input_size, hidden_size, num_layers=1, bias=True, batch_first=True,dropout=dropout)
        self.transformer_decoder = nn.TransformerDecoder(pos_decoder_layer, num_layers=1)

        self.final_projection = nn.Linear(256, 8) #  2 + 6: 2 for position, 2 for x, y translation, 6 for rotations

    def forward(self, x, v, t):
        # x: (Batch, SeqLen, 2)
        # t: (Batch, SeqLen)


        x_permuted = x.permute(0, 2, 1)
        f_shared = self.feature_extractor(x_permuted, v)
        x_decoder_embedding, (ht, cn) = self.output_embedding(x) # x_permute of shape: [batch_sz, 2, seq_length]
        f = self.transformer_decoder(x_decoder_embedding, f_shared.unsqueeze(1))
        v_out = self.final_projection(f)
        out_translation = v_out[...,:2]
        # out_translation =  out[...,2:4]
        out_rotation = v_out[...,2:]
        # out_r_mat = compute_rotation_matrix_from_ortho6d(out_rotation.reshape(-1,6))
        # # out_r_mat = out_r_mat.reshape(out_rotation.shape[0],out_rotation.shape[1],3,3)
        # one_vec = torch.ones(list(x.shape[:2]) + [1], device=x_permuted.device)
        # x_permuted_affine = torch.cat((x, one_vec), dim=-1)
        # out_p = x+ out_translation + torch.bmm(out_r_mat, x_permuted_affine.reshape(-1,3).unsqueeze(-1)).reshape(v_out.shape[0], v_out.shape[1],-1)[...,:2]
        # # it follows the transformer decoder

        # f_shared_2 = f_shared.permute(0, 2, 1)
        # f_p = self.pos_extractor(f_shared)
        # f_v = self.vel_extractor(f_shared)
        B, h_t = self.subspace_estimator(f_shared, t)
        # B_v, h_t_v = self._velocity_decoder(f_v, t[:,1:])

        return f_shared, B, h_t,  out_translation, out_rotation