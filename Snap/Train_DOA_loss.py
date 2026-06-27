import argparse
import os
import scipy.io as io
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from sklearn.metrics import f1_score
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def getargs():
    # os.environ['CUDA_LAUNCH_BLOCKING'] = '1'v
    # traffic config
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=200)
    parser.add_argument('--epoch_num', type=int, default=100)
    parser.add_argument('--block_size', type=int, default=10)
    parser.add_argument('--dir_name', type=str, default="Test")
    opt = parser.parse_args()

    # np.set_printoptions(precision=2)
    return opt
def load_data(filename):
    # data_contents = torch.load(filename)
    data_contents = io.loadmat(filename)
    Xt_Train = data_contents['Xt_Train']
    Rx_Train = data_contents['Rx_Train']
    Train_Labels = data_contents['Train_Labels']
    DOAs_Train = data_contents['DOAs_Train']
    Rx_Train = torch.from_numpy(Rx_Train).to(torch.complex64)
    Train_Labels = torch.from_numpy(Train_Labels).float()
    DOAs_Train = torch.from_numpy(DOAs_Train).float()
    Sig_train = torch.stack([Rx_Train.real, Rx_Train.imag], dim=1).float() #data_contents['Sig_train']
    
    return (Sig_train, Train_Labels, DOAs_Train)
def load_data_test(filename):
    data_contents = io.loadmat(filename)
    Xt_Test = data_contents['Xt_Test']
    Rx_Test = data_contents['Rx_Test']
    Test_Labels = data_contents['Test_Labels']
    DOAs_Test = data_contents['DOAs_Test']
    Rx_Test = torch.from_numpy(Rx_Test).to(torch.complex64)
    Test_Labels = torch.from_numpy(Test_Labels).float()
    DOAs_Test = torch.from_numpy(DOAs_Test).float()
    Sig_test = torch.stack([Rx_Test.real, Rx_Test.imag], dim=1).float() #data_contents['Sig_test']
    
    # DOAs_Test_Perturbed = data_contents['DOAs_Test_Perturbed']
    return (Sig_test, Test_Labels, DOAs_Test, DOAs_Test)
# helpers
def pair(t):
    return t if isinstance(t, tuple) else (t, t)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.1):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout),
                FeedForward(dim, mlp_dim, dropout = dropout)
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)

class ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool = 'cls', channels = 2, dim_head = 64, dropout = 0.1, emb_dropout = 0.):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_height, p2 = patch_width),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        self.to_latent = nn.Identity()

        self.mlp_head = nn.Linear(dim, num_classes)
        self.softmax = nn.Softmax( dim = 1)

    def forward(self, img):
        x = self.to_patch_embedding(img)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b = b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)

        x = self.transformer(x)

        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]

        x = self.to_latent(x)

        x = self.mlp_head(x)

        # x = self.softmax(x)
        return x

class TraninDataset(Dataset):
    def __init__(self, xn, xc):
        super().__init__()
        self.xn = xn
        self.xc = xc

    def __len__(self):
        return len(self.xn)

    def __getitem__(self, idx):
        return self.xn[idx], self.xc[idx]
 # 5. 测试评估
def evaluate_model(model, Sig, labels, threshold=0.5):
    model.eval()
    micro_f1 = 0
    macro_f1 = 0
    with torch.no_grad():
        logits = model(Sig).to(device)
        loss = criterion(logits, labels.to(device))
        outputs = model.softmax(logits)
        predicted_labels = (outputs > threshold).int()  # 应用阈值
        true_labels_np = labels.numpy()
        predicted_labels_np = predicted_labels.cpu().numpy()
        
        # 计算 F1-score
    micro_f1 = f1_score(true_labels_np, predicted_labels_np, average='micro',zero_division=0)
    macro_f1 = f1_score(true_labels_np, predicted_labels_np, average='macro',zero_division=0)
    print(f"Micro F1-score: {micro_f1:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    return outputs.cpu().detach().tolist(), loss, micro_f1, macro_f1

criterion = nn.CrossEntropyLoss()
  
def main():
    opt = getargs()
    epochs = opt.epoch_num
    block = opt.block_size
    batch_size = opt.batch_size
    Sig_train, Train_Labels, _  = load_data('./Samples/data_train.mat')
    Sig_test, Test_Labels, DOAs_Test, _   = load_data_test('./Samples/data_test.mat')
    output_path = "./outputs/epoch{}_batchsize{}_blocksize{}_{}".format(
        epochs, batch_size, block, opt.dir_name)
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    num_classes = 111
    # Min_DOA1 = torch.min(DOAs)
    # DOAs_To = DOAs.squeeze(1) - Min_DOA1  # 全为整数
    # labels = F.one_hot(DOAs_To, num_classes = num_classes).float()
    # Min_DOA2 = torch.min(DOAs_test)
    # DOAs_To = torch.round(DOAs_test.squeeze(1)  - Min_DOA2).long() # 全为整数
    # labels_Test = F.one_hot(DOAs_To, num_classes = num_classes).float().to(device)
    trainset = TraninDataset(Sig_train, Train_Labels)
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    model = ViT(image_size=24, patch_size=4, num_classes=num_classes, dim=128,depth=1, heads=2, mlp_dim=512).to(device)
    optimizer = optim.SGD(model.parameters(), lr=1e-3, momentum=0.99)

    # loss_train = list()
    # loss_test = list()
    # micro_f1 = list()
    # macro_f1 = list()
    Output_label_Test = list()
    for epoch in range(epochs):
        # Output_label_Train = list()
        model.train()
        running_loss = 0.0
        for id, (Sig, labels) in enumerate(train_loader):
            Sig, labels = Sig.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(Sig)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            if (id+1) % 100 == 0 or id == 0:
                print("Epoch : {:05d}, Batch : {:05d}, loss : {:.4f}".format(epoch+1, id+1, loss.item()))
            running_loss += loss.item()
            # Output_label_Train.append((outputs).cpu().detach().tolist())   ****慢得原因
        epoch_loss = running_loss / len(train_loader)
        # loss_train.append(epoch_loss)

        # Test data
        
        # Sig_test = Sig_test.to(device)
        # outputs_test, loss, micro, macro = evaluate_model(model, Sig_test.to(device), Test_Labels, threshold=0.5)
        # Output_label_Test, loss_test, micro_f1, macro_f1 = evaluate_model(model, Sig_test.to(device), Test_Labels, threshold=0.5)
        # loss_test.append(loss.item())
        # micro_f1.append(micro)
        # macro_f1.append(macro)
        # Output_label_Test.append(outputs_test)
        # model.eval()
        # running_test_loss = 0.0
        # correct = 0
        # with torch.no_grad():
            # Sig_test = Sig_test.to(device)
            # outputs_test = model(Sig_test).to(device)
            # loss = criterion(outputs_test, Test_Labels)
            # running_test_loss += loss.item()
            # _, predicted = torch.max(outputs_test.data, 1)
            # correct = (predicted == DOAs_To.to(device)).sum().item() / predicted.shape[0]
            # print(correct)
        # loss_test.append(loss.item())
        # accuracy.append(correct)
        # Output_label_Test.append((outputs_test).cpu().detach().tolist())
        
        print("Epoch : {:05d}, Train loss :{:.4f}, Test loss: {:.4f} ".format(epoch+1, epoch_loss, loss.item()))

    # save data
    # Output_DOA_Test = (predicted + Min_DOA1).cpu().tolist() 
    Output_label_Test, loss_test, micro_f1, macro_f1 = evaluate_model(model, Sig_test.to(device), Test_Labels, threshold=0.5)
    # io.savemat({"outputs_label_test": Output_label_Test, #"Output_label_Train": Output_label_Train,  "loss_train": loss_train, 
    #             "loss_test":loss_test, "micro_f1":micro_f1, "macro_f1": macro_f1},
    #              os.path.join(output_path, "Results.mat"))
    io.savemat(os.path.join(output_path, "Results.mat"), {"outputs_label_test": np.array(Output_label_Test)})

    torch.save(model.state_dict(), os.path.join(output_path, 'VIT.ckpt'))
        


if __name__ == "__main__":
    main()