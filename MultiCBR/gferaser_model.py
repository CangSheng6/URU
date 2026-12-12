import torch
import torch.nn as nn
import torch.nn.functional as F

class GFERaserModule(nn.Module):
    def __init__(self, dim, ablation="full"):
        super().__init__()
        self.ablation = ablation

        self.u_ln = nn.LayerNorm(dim * 2, eps=1e-6)
        self.b_ln = nn.LayerNorm(dim * 2, eps=1e-6)

        self.fc_forget_u = nn.Sequential(
            nn.Linear(dim * 2, dim * 2),
            nn.LeakyReLU(0.2),
            nn.Linear(dim * 2, dim),
            nn.Tanh()
        )
        self.fc_forget_b = nn.Sequential(
            nn.Linear(dim * 2, dim * 2),
            nn.LeakyReLU(0.2),
            nn.Linear(dim * 2, dim),
            nn.Tanh()
        )

        self.fc_graph_u = nn.Sequential(
            nn.Linear(dim * 2, dim * 2),
            nn.LeakyReLU(0.2),
            nn.Linear(dim * 2, dim),
            nn.Tanh()
        )
        self.fc_graph_b = nn.Sequential(
            nn.Linear(dim * 2, dim * 2),
            nn.LeakyReLU(0.2),
            nn.Linear(dim * 2, dim),
            nn.Tanh()
        )

        self.gate_u = nn.Sequential(
            nn.Linear(dim * 2, 1),
            nn.Sigmoid()
        )
        self.gate_b = nn.Sequential(
            nn.Linear(dim * 2, 1),
            nn.Sigmoid()
        )

        self.alpha_u = nn.Parameter(torch.tensor(0.0))
        self.alpha_b = nn.Parameter(torch.tensor(0.0))

        for m in self.fc_forget_u:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        for m in self.fc_forget_b:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        for m in self.fc_graph_u:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                m.weight.data *= 0.01
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
        for m in self.fc_graph_b:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                m.weight.data *= 0.01
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.constant_(self.gate_u[0].bias, -2.0)
        nn.init.constant_(self.gate_b[0].bias, -2.0)

    def forward(self, static_u_input, static_b_input):
        u_input = self.u_ln(static_u_input)
        b_input = self.b_ln(static_b_input)

        forget_u = self.fc_forget_u(u_input)
        graph_u = self.fc_graph_u(u_input)
        g_u = self.gate_u(u_input)

        forget_b = self.fc_forget_b(b_input)
        graph_b = self.fc_graph_b(b_input)
        g_b = self.gate_b(b_input)

        alpha_u_val = torch.sigmoid(self.alpha_u)
        alpha_b_val = torch.sigmoid(self.alpha_b)
        # ====================================================
        
        if self.ablation == "wo_forget":
            forget_u = torch.zeros_like(forget_u)
            forget_b = torch.zeros_like(forget_b)
        elif self.ablation == "wo_graph":
            graph_u = torch.zeros_like(graph_u)
            graph_b = torch.zeros_like(graph_b)
        elif self.ablation == "wo_gate":
            g_u = torch.ones_like(g_u)
            g_b = torch.ones_like(g_b)

        scaled_forget_u = alpha_u_val * forget_u
        scaled_graph_u = g_u * graph_u
        delta_u = scaled_forget_u + scaled_graph_u

        scaled_forget_b = alpha_b_val * forget_b
        scaled_graph_b = g_b * graph_b
        delta_b = scaled_forget_b + scaled_graph_b

        with torch.no_grad():
            telemetry = {
                "alpha_u": alpha_u_val.item(),
                "alpha_b": alpha_b_val.item(),
                "gate_u": g_u.mean().item(),
                "gate_b": g_b.mean().item(),
                "f_mag_u": scaled_forget_u.norm(dim=1).mean().item(),
                "g_mag_u": scaled_graph_u.norm(dim=1).mean().item(),
                "res_u": delta_u.norm(dim=1).mean().item(),
                "res_b": delta_b.norm(dim=1).mean().item()
            }

        return delta_u, delta_b, telemetry

def info_nce_loss(emb1, emb2, temp=0.2):
    if emb1.dim() > 2: emb1 = emb1.view(emb1.size(0), -1)
    if emb2.dim() > 2: emb2 = emb2.view(emb2.size(0), -1)
    emb1 = F.normalize(emb1, dim=1)
    emb2 = F.normalize(emb2, dim=1)
    pos_score = torch.exp(torch.sum(emb1 * emb2, dim=1) / temp)
    matrix = torch.matmul(emb1, emb2.transpose(0, 1))
    ttl_score = torch.sum(torch.exp(matrix / temp), dim=1)
    loss = -torch.log(pos_score / (ttl_score + 1e-10))
    return torch.mean(loss)