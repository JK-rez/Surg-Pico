"""InfoNCE regularisation on the shared trunk latent (Supplementary Note 3)."""
import torch
import torch.nn.functional as F


class TrunkNCE:
    def __init__(self, clip_video, dim, tau=0.2, parity=1.0, min_neg=64, device="cpu"):
        self.video = torch.as_tensor(clip_video, device=device)
        self.bank = torch.zeros(self.video.numel(), dim, device=device)
        self.seen = torch.zeros(self.video.numel(), dtype=torch.bool, device=device)
        self.tau, self.parity, self.min_neg = tau, parity, min_neg
        self.lam, self.ratios = None, []

    @torch.no_grad()
    def write(self, rows, hk):
        self.bank[rows], self.seen[rows] = hk, True

    def loss(self, h, hk, video):
        """None while the bank holds fewer than `min_neg` other-trial clips."""
        neg = self.seen & (self.video != video)
        if int(neg.sum()) < self.min_neg:
            return None
        q, p = F.normalize(h, dim=1), F.normalize(hk, dim=1)
        n = F.normalize(self.bank[neg], dim=1)
        logits = torch.cat([(q * p).sum(1, keepdim=True), q @ n.t()], 1) / self.tau
        return F.cross_entropy(logits, torch.zeros_like(logits[:, 0], dtype=torch.long))

    def observe(self, l_nce, l_rest, h):
        """Record ||dL_nce/dh|| / ||dL_rest/dh|| while the weight is unset."""
        g_nce, = torch.autograd.grad(l_nce, h, retain_graph=True)
        g_rest, = torch.autograd.grad(l_rest, h, retain_graph=True)
        if g_rest.norm() > 0:
            self.ratios.append(float(g_nce.norm() / g_rest.norm()))

    def resolve(self):
        """Freeze lambda after the first active epoch: gradient parity r."""
        if self.lam is None and self.ratios:
            self.lam = self.parity / (sum(self.ratios) / len(self.ratios))
