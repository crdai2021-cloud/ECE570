# pip install torch numpy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_torch
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sgdml.train import GDMLTrain
from sgdml.predict import GDMLPredict

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# === 1) 加载数据（取前100条） ===
data = np.load(r"C:\Users\dai294\OneDrive - purdue.edu\Course\ECE570\rmd17_ethanol.npz")  # 或你的 npz
R = data['coords']      # (M, N, 3)
E = data['energies']    # (M,)
F = data['forces']      # (M, N, 3)
Atom=R.shape[1]

R_tor = torch.tensor(R, dtype=torch.float32, device=device)           # (B,N,3)
E_tor = torch.tensor(E, dtype=torch.float32, device=device)           # (B,)
F_tor = torch.tensor(F, dtype=torch.float32, device=device)           # (B,N,3)


N_demo = 1000
R_train,E_train,F_train = R_tor[:N_demo,:,:], E_tor[:N_demo], F_tor[:N_demo,:,:]
train_loader = DataLoader(TensorDataset(R_train,E_train,F_train), batch_size=64, shuffle=True)
R_te,E_te,F_te = R_tor[N_demo+1:2*N_demo], E_tor[N_demo+1:2*N_demo], F_tor[N_demo+1:2*N_demo]
test_loader = DataLoader(TensorDataset(R_te,E_te,F_te), batch_size=64, shuffle=False)

# === 2) Torch 张量 & 标准化设置 ===



# === 3) 构造“上三角距离”特征（在计算图中基于 coords 现算，便于 autograd）===
# 预先生成上三角索引
tri = torch.triu_indices(Atom, Atom, offset=1, device=device)  # (2, n_pairs)

def pairwise_upper_from_coords(R_batch):
    diff = R_batch[:, :, None, :] - R_batch[:, None, :, :]
    D = torch.linalg.norm(diff, dim=-1)  # (B,N,N)
    return D[:, tri[0], tri[1]]
with torch.no_grad():
    D_all = pairwise_upper_from_coords(R_train)        # (B, n_pairs)
    D_mu = D_all.mean(dim=0)
    D_std = D_all.std(dim=0).clamp_min(1e-8)
def featurize(R_batch):
    D = pairwise_upper_from_coords(R_batch)
    return (D - D_mu) / D_std

# === 4) 定义 MLP 模型（输入：距离上三角向量 → 输出：标量能量）===
in_dim = (Atom*(Atom-1))//2

class mlp(nn.Module):
    def __init__(self,h1=512, h2=256, output=1):
        super(mlp, self).__init__() 
        self.linear1 = nn.Linear(in_dim, h1)
        self.linear2 = nn.Linear(h1, h2)
        self.fc = nn.Linear(h2, output)  
        

    def forward(self, x):
        x = F_torch.silu(self.linear1(x))
        x = F_torch.silu(self.linear2(x))
        x = self.fc(x)
        return x

MLP=mlp().to(device)
opt = torch.optim.Adam(MLP.parameters(), lr=1e-3)
wE, wF = 0.1, 5   # 力为主，能量为辅

# 小批量（用全部也行）
loader = train_loader
loss_total_list = []
loss_E_list = []
loss_F_list = []
for epoch in range(1000):
    MLP.train()
    total_loss = total_e = total_f = 0.0
    for Rb, Eb, Fb in loader:
        opt.zero_grad()
        Db = featurize(Rb)                 # (B, n_pairs)
        Eb_pred = MLP(Db).squeeze(-1)      # (B,)
        Rb.requires_grad_(True)
        Db_for_grad = featurize(Rb)
        Eb_for_grad = MLP(Db_for_grad).squeeze(-1)  # (B,)
        grad_R = torch.autograd.grad(Eb_for_grad.sum(), Rb, create_graph=False)[0]  # (B,N,3)
        Fb_pred = -grad_R
        loss_E = nn.functional.mse_loss(Eb_pred, Eb)
        loss_F = nn.functional.mse_loss(Fb_pred, Fb)
        loss = wE*loss_E + wF*loss_F
        loss.backward()
        opt.step()
        total_loss += loss.item()*len(Rb)
        total_e    += loss_E.item()*len(Rb)
        total_f    += loss_F.item()*len(Rb)
        Rb.requires_grad_(False) 
    avg_loss = total_loss / len(train_loader.dataset)
    avg_e = total_e / len(train_loader.dataset)
    avg_f = total_f / len(train_loader.dataset)
    loss_total_list.append(avg_loss)
    loss_E_list.append(avg_e)
    loss_F_list.append(avg_f)
    n = len(loader.dataset)
    print(f"Epoch {epoch+1:02d} | Loss {total_loss/n:.4f} | E {total_e/n:.4f} | F {total_f/n:.4f}")

gdml = GDMLTrain()
task = gdml.create_task(
    R=R_train,
    F=F_train,
    E=E_train,
    sig=100,     # RBF 核宽度
    lam=1e-10,   # 正则化
    use_E=True, # 如果没有能量，只训练力
)

# === 6) 简单评估（MAE）===
def MAE_cal(model,dataloader):
    model.eval()
    mae_E_sum, nE = 0.0, 0
    with torch.no_grad():
        for Rb, Eb, _ in dataloader:
            Rb, Eb = Rb.to(device), Eb.to(device)
            Db = featurize(Rb).to(device)
            E_pred = model(Db)                 # 绝对能量，未平移
            mae_E_sum += (E_pred - Eb).abs().sum().item()
            nE += Eb.numel()
    # 力（需要 autograd，单独一遍）
    F_abs_sum, nF = 0.0, 0
    for Rb, _, Fb in dataloader:
        Rb = Rb.to(device).clone().detach().requires_grad_(True)
        Db = featurize(Rb).to(device)
        E_sum = model(Db).sum()
        grad_R = torch.autograd.grad(E_sum, Rb, create_graph=False)[0]
        F_pred = -grad_R.detach()
        Fb = Fb.to(device)
        F_abs_sum += (F_pred - Fb).abs().sum().item()
        nF += Fb.numel()
    return mae_E_sum/nE, F_abs_sum/nF

plt.figure(figsize=(8,5))
plt.plot(loss_total_list, label='Total Loss', color='black', linewidth=2)
plt.plot(loss_E_list, label='Energy Loss (MSE)', color='orange', linestyle='--')
plt.plot(loss_F_list, label='Force Loss (MSE)', color='royalblue', linestyle='--')

plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss (MSE)', fontsize=12, labelpad=-10)
plt.title('Training Loss Curves', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.yscale('log')
plt.show()

PATH_mlp = './MD_mlp.pth'
torch.save(MLP.state_dict(), PATH_mlp)
# Load the model from saved path
mlp_test = mlp().to(device)
mlp_test.load_state_dict(torch.load(PATH_mlp))

E_mae,F_norm_mae=MAE_cal(mlp_test,test_loader)

print(f"Test MAE(E): {E_mae:.4f} kcal/mol,  MAE(F): {F_norm_mae:.4f} kcal/mol/Å")