import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureExtractor(nn.Module):
    def __init__(self, dropout_rate=0):
        super(FeatureExtractor, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(
                in_channels=2, out_channels=64, kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate),
            nn.Conv1d(
                in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate),
            nn.Conv1d(
                in_channels=128, out_channels=512, kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate),
        )

        self.max_pool = nn.AdaptiveMaxPool1d(output_size=1)

        self.linear_layers = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.conv_layers(x)

        x = self.max_pool(x)
        x = x.squeeze(-1)

        x = self.linear_layers(x)
        x_norm = F.normalize(x, p=2, dim=1)
        return x_norm


class FeatureExtractorTransformer(nn.Module):
    def __init__(self, dropout_rate=0):
        super(FeatureExtractorTransformer, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(
                in_channels=2, out_channels=64, kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate),
            nn.Conv1d(
                in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate),
            nn.Conv1d(
                in_channels=128, out_channels=512, kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate),
        )

        self.max_pool = nn.AdaptiveMaxPool1d(output_size=1)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=512,
            nhead=8,
            dim_feedforward=1024,
            dropout=dropout_rate,
            batch_first=True,
        )
        # num layers may be adjusted:
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.final_projection = nn.Linear(512, 128)

    def forward(self, x):
        x = self.conv_layers(x)

        x = self.max_pool(x)
        x = x.squeeze(-1)

        x = self.transformer(x)
        x = self.final_projection(x)
        x_norm = F.normalize(x, p=2, dim=1)
        return x_norm

class VelocityFeatureExtractorTransformer(nn.Module):
    def __init__(self, dropout_rate=0, in_channels=4):
        super(VelocityFeatureExtractorTransformer, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels, out_channels=512, kernel_size=3, stride=1, padding='same'
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate),
            nn.Conv1d(
                in_channels=512, out_channels=128, kernel_size=3, stride=1, padding='same'
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate),
            nn.Conv1d(
                in_channels=128, out_channels=in_channels, kernel_size=3, stride=1, padding='same'
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate),
        )

        self.max_pool = nn.AdaptiveMaxPool1d(output_size=1)
        self.conv_layers_after_residual = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels, out_channels=512, kernel_size=3, stride=1, padding='same'
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=512,
            nhead=8,
            dim_feedforward=1024,
            dropout=dropout_rate,
            batch_first=True,
        )
        # num layers may be adjusted:
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.final_projection = nn.Linear(512, 128)

    def forward(self, x):
        # 1. calculate the pairwise distance between points along the point dimension, assume [batch_size, nb_points, 2]
        # the original input x is of shape [batch_size, 2, seq_length]

        # x = x.permute(0, 2, 1)
        # x_diff = x
        # x_diff = F.normalize(x_diff, p=2, dim=-1) #x_diff/(torch.norm(x_diff, p=2, dim=-1, keepdim=True) + 1e-8)
        # one_vec = torch.ones(list(x_diff.shape[:2]) + [1], device=x_diff.device)
        # x_diff = torch.cat((x_diff, one_vec), dim=-1)
        # x_diff_1 = x_diff[:,:-1]
        # x_diff_2 = x_diff[:,1:]
        #
        # x_diff1_permute = x_diff_1.reshape(-1, x_diff.shape[-1])
        # x_diff2_permute = x_diff_2.reshape(-1, x_diff.shape[-1])
        # # 2. calculate cross product layers
        #
        #
        # axis_vec =torch.cross(x_diff1_permute, x_diff2_permute, dim=1)
        # axis_vec = axis_vec.reshape(x_diff_1.size())
        # axis_vec = axis_vec/(torch.norm(axis_vec, dim=-1, p=2, keepdim=True)+1e-8) # [batch_size, nb_points, 2]
        #
        # w = torch.sum(x_diff_1 *x_diff_2,-1).unsqueeze(-1) # torch.bmm(x_diff_1, x_diff_2) # [batch_size, nb_points, 1]
        #
        # cos_w_2 = torch.sqrt((1+w)/2 + 1e-8)
        # sin_w_2 = torch.sqrt(abs((1-w)/2) + 1e-8)
        # x_in = torch.concatenate( [cos_w_2, axis_vec*sin_w_2], dim=-1) #[batch_size, nb_points, 3]
        # x = torch.permute(x, (0, 2, 1)) #  feed this for convolution layer

        x_in = x.permute(0,2,1)
        residual = x_in
        x_in = self.conv_layers(x_in)


        x_in = x_in + residual
        x_in = self.conv_layers_after_residual(x_in)
        x_in = self.max_pool(x_in)
        x_in = x_in.squeeze(-1)

        x_in = self.transformer(x_in)
        x_in = self.final_projection(x_in)
        x_norm = F.normalize(x_in, p=2, dim=1)
        return x_norm

class PositionVelocityFeatureExtractorTransformer(nn.Module):
    def __init__(self, dropout_rate=0, velocity_in_channels=4):
        super(PositionVelocityFeatureExtractorTransformer, self).__init__()
        self.position_feature_extractor = FeatureExtractorTransformer()
        self.velocity_feature_extractor = VelocityFeatureExtractorTransformer(in_channels=velocity_in_channels)
        self.share_layer = FeatureExtractorTransformerWithResidualLayer()

    def forward(self, x, v):

        # (Batch, 2, SeqLen) for Conv1d
        f = self.position_feature_extractor(x)
        f_vec = self.velocity_feature_extractor(v)
        f_shared = torch.cat([f,f_vec],-1)
        # f_shared = self.share_layer(f_shared)

        return f_shared


class FeatureExtractorTransformerWithResidualLayer(nn.Module):
    def __init__(self, dropout_rate=0, input_shape = 128*2, conv_out_channels = 256, include_transformer = True):
        super(FeatureExtractorTransformerWithResidualLayer, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(
                in_channels=input_shape, out_channels=128, kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate),
            nn.Conv1d(
                in_channels=128, out_channels=64, kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate),
            nn.Conv1d(
                in_channels=64, out_channels=conv_out_channels, kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate),
        )

        self.max_pool = nn.AdaptiveMaxPool1d(output_size=1)

        self.conv_layers_after_residual = nn.Sequential(
            nn.Conv1d(
                in_channels=conv_out_channels, out_channels=512, kernel_size=3, stride=1, padding='same'
            ),
            nn.ReLU(),
            nn.Dropout1d(dropout_rate))

        self.include_transformer = include_transformer
        if include_transformer:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=512,
                nhead=8,
                dim_feedforward=1024,
                dropout=dropout_rate,
                batch_first=True,
            )
            # num layers may be adjusted:
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.final_projection = nn.Linear(512, 128)

    def forward(self, x):
        x = x.view(list(x.shape)+[1]) # unsqueeze(-1)
        residual = x
        out = self.conv_layers(x)
        out = out + residual
        out = self.max_pool(out)
        out = self.conv_layers_after_residual(out)
        out = out.view(out.shape[:2])
        if self.include_transformer:
            out = self.transformer(out)
        out = self.final_projection(out)
        x_norm = F.normalize(out, p=2, dim=1)
        return x_norm