import torch.nn as nn
import torch


class SubspaceEstimator(nn.Module):
    def __init__(
        self,
        alph0=False,
        embedding_dimension=128,
        num_basis_functions=64,
        subspace_rank=4,
        dropout_rate=0.0,
    ):
        super(SubspaceEstimator, self).__init__()
        self.num_basis_functions = num_basis_functions
        self.subspace_rank = subspace_rank
        self.alph0 = alph0

        self.coeff_net = nn.Sequential(
            nn.Linear(embedding_dimension, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 512),
        )

        self.mu_basis = nn.Parameter(torch.randn(self.num_basis_functions))
        self.alpha_basis = nn.Parameter(torch.randn(self.num_basis_functions))
        self.beta_basis = nn.Parameter(torch.randn(self.num_basis_functions))
        self.gamma_basis = nn.Parameter(torch.randn(self.num_basis_functions))

        self.activation = nn.ReLU()

    def calculate_basis_functions(self, t):
        t_reshaped = t.unsqueeze(-1)  # (Batch, SequenceLength, 1)

        mu_reshaped = self.mu_basis.view(1, 1, -1)  # (1,1,N=64)
        alpha_reshaped = self.alpha_basis.view(1, 1, -1)  # (1,1,N=64)
        beta_reshaped = self.beta_basis.view(1, 1, -1)  # (1,1,N=64)
        gamma_reshaped = self.gamma_basis.view(1, 1, -1)  # (1,1,N=64)

        term1 = torch.exp(-((alpha_reshaped * (t_reshaped - mu_reshaped)) ** 2))
        term2 = torch.cos(beta_reshaped * t_reshaped + gamma_reshaped)
        h_t = term1 * term2
        return h_t  # (Batch, SequenceLength, N=64)

    def calculate_H_matrix(self, h_t):
        batch_size, seq_len, N = h_t.shape
        H_width = 2 * N
        H_height = 2 * seq_len

        H = torch.zeros(batch_size, H_height, H_width, device=h_t.device)

        H[:, 0::2, 0:N] = h_t
        H[:, 1::2, N:H_width] = h_t
        return H

    def forward(self, f, t):
        batch_size = f.shape[0]

        h_t = self.calculate_basis_functions(t)
        H = self.calculate_H_matrix(h_t)

        coefficients = self.coeff_net(f)
        omega = coefficients.view(
            batch_size, 2 * self.num_basis_functions, self.subspace_rank
        )
        B = torch.bmm(H, omega)
        I_blk = torch.eye(2, self.subspace_rank, device=B.device)  # 2×4
        B[:, :2, : self.subspace_rank] = I_blk
        return B, h_t


class VelocitySubspaceEstimator(nn.Module):
    def __init__(
        self,
        alph0=False,
        embedding_dimension=128,
        num_basis_functions=64,
        subspace_rank=4,
        dropout_rate=0.0,
    ):
        super(VelocitySubspaceEstimator, self).__init__()
        self.num_basis_functions = num_basis_functions
        self.subspace_rank = subspace_rank
        self.alph0 = alph0

        self.coeff_net = nn.Sequential(
            nn.Linear(embedding_dimension, 512*2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512*2, 1024),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 512*2),
        )

        self.mu_basis = nn.Parameter(torch.randn(self.num_basis_functions))
        self.alpha_basis = nn.Parameter(torch.randn(self.num_basis_functions))
        self.beta_basis = nn.Parameter(torch.randn(self.num_basis_functions))
        self.gamma_basis = nn.Parameter(torch.randn(self.num_basis_functions))

        self.activation = nn.ReLU()

    def calculate_basis_functions(self, t):
        t_reshaped = t.unsqueeze(-1)  # (Batch, SequenceLength, 1)

        mu_reshaped = self.mu_basis.view(1, 1, -1)  # (1,1,N=64)
        alpha_reshaped = self.alpha_basis.view(1, 1, -1)  # (1,1,N=64)
        beta_reshaped = self.beta_basis.view(1, 1, -1)  # (1,1,N=64)
        gamma_reshaped = self.gamma_basis.view(1, 1, -1)  # (1,1,N=64)

        term1 = torch.exp(-((alpha_reshaped * (t_reshaped - mu_reshaped)) ** 2))
        term2 = torch.cos(beta_reshaped * t_reshaped + gamma_reshaped)
        h_t = term1 * term2
        return h_t  # (Batch, SequenceLength, N=64)

    def calculate_H_matrix(self, h_t):
        batch_size, seq_len, N = h_t.shape
        H_width = 4 * N
        H_height = 4 * seq_len

        H = torch.zeros(batch_size, H_height, H_width, device=h_t.device)

        H[:, 0::4, 0:N] = h_t
        H[:, 1::4, N:2*N] = h_t
        H[:, 2::4, 2*N:3*N] = h_t
        H[:, 3::4, 3 * N:H_width] = h_t
        return H

    def forward(self, f, t):
        batch_size = f.shape[0]

        h_t = self.calculate_basis_functions(t)
        H = self.calculate_H_matrix(h_t)

        coefficients = self.coeff_net(f)
        omega = coefficients.view(
            batch_size, 4 * self.num_basis_functions, self.subspace_rank
        )
        B = torch.bmm(H, omega)
        I_blk = torch.eye(4, self.subspace_rank, device=B.device)  # 2×4
        B[:, :4, : self.subspace_rank] = I_blk
        return B, h_t

class GeneralizedSubspaceEstimator(nn.Module):
    def __init__(
        self,
        alph0=False,
        embedding_dimension=128,
        num_basis_functions=64,
        subspace_rank=4,
        dropout_rate=0.0,
        output_dim = 8
    ):
        super(GeneralizedSubspaceEstimator, self).__init__()
        self.num_basis_functions = num_basis_functions
        self.subspace_rank = subspace_rank
        self.alph0 = alph0
        self.output_dim = output_dim

        self.coeff_net = nn.Sequential(
            nn.Linear(embedding_dimension, 512*2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512*2, 1024),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, output_dim*subspace_rank*num_basis_functions),
        )

        self.mu_basis = nn.Parameter(torch.randn(self.num_basis_functions))
        self.alpha_basis = nn.Parameter(torch.randn(self.num_basis_functions))
        self.beta_basis = nn.Parameter(torch.randn(self.num_basis_functions))
        self.gamma_basis = nn.Parameter(torch.randn(self.num_basis_functions))

        self.activation = nn.ReLU()

    def calculate_basis_functions(self, t):
        t_reshaped = t.unsqueeze(-1)  # (Batch, SequenceLength, 1)

        mu_reshaped = self.mu_basis.view(1, 1, -1)  # (1,1,N=64)
        alpha_reshaped = self.alpha_basis.view(1, 1, -1)  # (1,1,N=64)
        beta_reshaped = self.beta_basis.view(1, 1, -1)  # (1,1,N=64)
        gamma_reshaped = self.gamma_basis.view(1, 1, -1)  # (1,1,N=64)

        term1 = torch.exp(-((alpha_reshaped * (t_reshaped - mu_reshaped)) ** 2))
        term2 = torch.cos(beta_reshaped * t_reshaped + gamma_reshaped)
        h_t = term1 * term2
        return h_t  # (Batch, SequenceLength, N=64)

    def calculate_H_matrix(self, h_t):
        batch_size, seq_len, N = h_t.shape
        H_width = self.output_dim * N
        H_height = self.output_dim * seq_len

        H = torch.zeros(batch_size, H_height, H_width, device=h_t.device)
        for i in range(self.output_dim):
            H[:, i::self.output_dim, i*N:(i+1)*N] = h_t

        return H

    def forward(self, f, t):
        batch_size = f.shape[0]

        h_t = self.calculate_basis_functions(t)
        H = self.calculate_H_matrix(h_t)

        coefficients = self.coeff_net(f)
        omega = coefficients.view(
            batch_size, self.output_dim * self.num_basis_functions, self.subspace_rank
        )
        B = torch.bmm(H, omega)
        I_blk = torch.eye(self.output_dim, self.subspace_rank, device=B.device)  # 2×4
        B[:, :self.output_dim, : self.subspace_rank] = I_blk
        return B, h_t