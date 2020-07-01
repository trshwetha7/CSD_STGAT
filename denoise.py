import numpy as np
import torch


class graph_denoiser(object):
    def __init__(self, g, alpha=10):
        """
        Args:
            g: The adjacency matrix in question. Torch tensor.
            alpha: Tuning parameter for denoising.
        """
        if isinstance(g, np.ndarray):
            g = torch.from_numpy(g)
        self.filter = get_denoise_filter(g, alpha)

    def denoise(self, x):
        """
        Args:
            x: A torch tensor to be denoised.
        """

        if x.dim()==4:
            change = True
        else:
            change = False
        if change:
            x = x.squeeze(2).squeeze(2)
        denoised_x = torch.mm(self.filter, x.double())
        if change:
            denoised_x = x.unsqueeze(2).unsqueeze(2)

        return denoised_x


def get_denoise_filter(adj, alpha=10):
    """
    Args:
        A: A is the adjacency matrix in question.
        Either a numpy array or torch tensor.
        alpha: Tuning parameter for denoising.
    """
    assert adj.shape[0] == adj.shape[1]
    get_tensor = False

    if torch.is_tensor(adj):
        # Convert to numpy array
        get_tensor = True
        adj = adj.numpy()

    if np.all(np.abs(np.diagonal(adj) - np.ones(adj.shape[0])) < 1e-10):
        # Remove self-loops, if any
        adj = adj - np.eye(adj.shape[0])

    if np.all(np.abs(adj - adj.T) < 1e-10):
        L, GFT_inv = np.linalg.eigh(adj)
    else:
        raise NotImplementedError(
            "Currently only Hermitian matrices are supported.")

    GFT = np.linalg.inv(GFT_inv)

    # Polynomial filter
    L_new = np.diag(1 / (1 + alpha * np.power(1 - L, 2)))

    F = np.matmul(np.matmul(GFT_inv, L_new), GFT)

    if get_tensor:
        F = torch.from_numpy(F)

    return F
