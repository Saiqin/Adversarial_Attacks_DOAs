import argparse
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import scipy.io as io
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
from Train_DOA_loss import ViT
from sklearn.metrics import f1_score


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def getargs():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--epoch_num", type=int, default=100)
    parser.add_argument("--block_size", type=int, default=10)
    parser.add_argument("--dir_name", type=str, default="Test")

    # XT-domain MIM attack hyperparameters
    parser.add_argument(
        "--eps_list",
        type=float,
        nargs="+",
        default=[0.01, 0.1, 0.5, 1, 2, 3]
    )
    parser.add_argument("--min_error", type=float, default=1.0)
    parser.add_argument("--max_error", type=float, default=4.0)
    parser.add_argument("--kappa", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)

    # MIM 特有参数
    parser.add_argument("--momentum", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=2)

    return parser.parse_args()


# =========================
# Load data
# =========================
def load_data_test(filename):
    data_contents = io.loadmat(filename)

    Rx_Test = data_contents["Rx_Test"]
    Test_Labels = data_contents["Test_Labels"]
    DOAs_Test = data_contents["DOAs_Test"]
    Xt_Raw = data_contents["Xt_Test"]

    # Rx_Test 是固定大小，可以直接转 tensor
    Rx_Test = torch.from_numpy(Rx_Test).to(torch.complex64)

    Test_Labels = torch.from_numpy(Test_Labels).float()
    DOAs_Test = torch.from_numpy(DOAs_Test).float()

    # 原始 covariance input
    Sig_test = torch.stack([Rx_Test.real, Rx_Test.imag], dim=1).float()

    # =========================
    # Xt_Test 可能是 MATLAB cell，也可能是普通数组
    # =========================
    if isinstance(Xt_Raw, np.ndarray) and Xt_Raw.dtype == object:
        Xt_Test = []

        # MATLAB 默认列优先，所以这里用 order="F"
        for X in Xt_Raw.ravel(order="F"):
            X = np.asarray(X)
            X = np.squeeze(X)

            if X.ndim != 2:
                raise ValueError(f"Each Xt cell should be 2D, but got shape {X.shape}")

            X = torch.from_numpy(X).to(torch.complex64)
            Xt_Test.append(X)

        print(f"Loaded Xt_Test as MATLAB cell/list.")
        print(f"Number of Xt samples = {len(Xt_Test)}")
        print(f"Example Xt_Test[0] shape = {Xt_Test[0].shape}")

    else:
        # 如果 Xt_Test 本来就是规则数组，比如 [B, N, Snap]
        Xt_Test = torch.from_numpy(Xt_Raw).to(torch.complex64)
        print(f"Loaded Xt_Test as tensor, shape = {Xt_Test.shape}")

    return Sig_test, Test_Labels, DOAs_Test, Xt_Test


# =========================
# Convert Xt to covariance-model input
# =========================
def xt_to_sig(Xt):
    """
    Xt: complex tensor, shape [B, N, Snap]
    return Sig: real tensor, shape [B, 2, N, N]
    """
    if Xt.ndim == 2:
        Xt = Xt.unsqueeze(0)

    snap = Xt.shape[-1]
    Rx = Xt @ Xt.conj().transpose(-1, -2) / snap

    fro_norm = torch.linalg.norm(Rx, ord="fro", dim=(-2, -1), keepdim=True)
    Rx = Rx / (fro_norm + 1e-8)

    Sig = torch.stack([Rx.real, Rx.imag], dim=1).float()

    return Sig


def xt_list_to_sig(Xt_list):
    """
    Xt_list: list, 每个元素 shape = [N, Snap_i]
    return: Sig_all, shape = [B, 2, N, N]

    虽然每个 Xt 的 Snap_i 不同，
    但是算出来的 covariance 都是 N x N，
    所以 Sig 可以拼接。
    """
    Sig_list = []

    for X in Xt_list:
        X = X.to(device)

        if X.ndim == 2:
            X = X.unsqueeze(0)

        Sig = xt_to_sig(X)
        Sig_list.append(Sig.cpu())

    Sig_all = torch.cat(Sig_list, dim=0)

    return Sig_all


# =========================
# Helper functions
# =========================
def label_to_index(labels):
    if labels.ndim == 2 and labels.shape[1] > 1:
        return labels.argmax(dim=1).long()
    return labels.view(-1).long()


def index_to_angle(idx, search_range):
    sr = torch.tensor(search_range, device=idx.device, dtype=torch.float32)
    return sr[idx]


def angle_error_from_indices(pred_idx, true_idx, search_range):
    pred_angle = index_to_angle(pred_idx, search_range)
    true_angle = index_to_angle(true_idx, search_range)
    return torch.abs(pred_angle - true_angle)


def range_score(error, min_error, max_error):
    if min_error <= error <= max_error:
        return 0.0
    if error < min_error:
        return float(min_error - error)
    return float(error - max_error)


def get_allowed_indices(true_idx, search_range, min_error=1.0, max_error=4.0):
    true_idx = int(true_idx)

    sr = np.asarray(search_range, dtype=float)
    true_angle = sr[true_idx]

    err = np.abs(sr - true_angle)
    allowed = np.where((err >= min_error) & (err <= max_error))[0].tolist()

    return allowed


def band_margin_loss(logits, allowed_idx, kappa=0.0):
    """
    Band loss:
    只要求预测进入 [min_error, max_error] 的角度误差区间。
    """
    if len(allowed_idx) == 0:
        raise ValueError("allowed_idx is empty. Check min_error, max_error, and search_range.")

    allowed_idx = torch.tensor(
        allowed_idx,
        device=logits.device,
        dtype=torch.long
    )

    inside_logits = logits[:, allowed_idx]
    max_inside = inside_logits.max(dim=1).values

    mask = torch.ones_like(logits, dtype=torch.bool)
    mask[:, allowed_idx] = False

    max_outside = logits.masked_fill(~mask, -1e9).max(dim=1).values

    return F.relu(max_outside - max_inside + kappa).mean()


# =========================
# Evaluation
# =========================
def evaluate_model(model, Sig, labels, search_range, min_error=1.0, max_error=4.0):
    model.eval()
    ce = nn.CrossEntropyLoss()

    with torch.no_grad():
        Sig = Sig.to(device)
        true_idx = label_to_index(labels).to(device)

        logits = model(Sig)
        loss = ce(logits, true_idx)

        outputs = torch.softmax(logits, dim=1)
        pred_idx = outputs.argmax(dim=1)

        acc = (pred_idx == true_idx).float().mean().item()
        angle_error = angle_error_from_indices(pred_idx, true_idx, search_range)

        success = (angle_error >= min_error) & (angle_error <= max_error)
        success_rate = success.float().mean().item()

        true_np = true_idx.cpu().numpy()
        pred_np = pred_idx.cpu().numpy()

        micro_f1 = f1_score(
            true_np,
            pred_np,
            average="micro",
            zero_division=0
        )

        macro_f1 = f1_score(
            true_np,
            pred_np,
            average="macro",
            zero_division=0
        )

    print(f"Accuracy: {acc:.4f}")
    print(f"Micro F1-score: {micro_f1:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"Intra-beam success rate: {success_rate:.4f}")
    print(f"Mean angle error: {angle_error.float().mean().item():.4f} degrees")

    return outputs.cpu().numpy().tolist(), loss.item(), acc, micro_f1, macro_f1


def evaluate_xt_model(model, Xt, labels, search_range, min_error=1.0, max_error=4.0):
    """
    Xt 可以是 tensor，也可以是 list。
    如果 Xt 是 list，说明每个样本快拍数不同。
    """
    if isinstance(Xt, list):
        Sig = xt_list_to_sig(Xt)
    else:
        Sig = xt_to_sig(Xt.to(device))

    return evaluate_model(
        model,
        Sig,
        labels,
        search_range=search_range,
        min_error=min_error,
        max_error=max_error,
    )


# =========================
# XT-domain MIM attack
# =========================
def band_mim_one_sample_xt(
    model,
    xt0,
    true_idx,
    eps,
    search_range,
    min_error,
    max_error,
    steps=15,
    alpha=None,
    momentum=1.0,
    kappa=0.0,
):
    """
    对单个样本做 XT-domain MIM attack.

    xt0 shape: [1, N, Snap_i]
    """
    model.eval()

    if alpha is None:
        alpha = float(eps) / 4.0

    xt0 = xt0.detach().clone().to(device)

    if xt0.ndim == 2:
        xt0 = xt0.unsqueeze(0)

    true_idx_tensor = torch.tensor(
        [int(true_idx)],
        device=device,
        dtype=torch.long
    )

    allowed_idx = get_allowed_indices(
        true_idx=true_idx,
        search_range=search_range,
        min_error=min_error,
        max_error=max_error
    )

    xt_adv = xt0.detach().clone()

    # MIM 核心：动量累加器
    g_momentum = torch.zeros_like(xt0, dtype=torch.complex64).to(device)

    for _ in range(steps):
        xt_adv.requires_grad_(True)

        Sig_adv = xt_to_sig(xt_adv)
        logits = model(Sig_adv)

        loss = band_margin_loss(
            logits,
            allowed_idx,
            kappa=kappa
        )

        model.zero_grad()

        if xt_adv.grad is not None:
            xt_adv.grad.zero_()

        loss.backward()

        grad = xt_adv.grad.detach()

        # MIM: 梯度 L1 归一化
        grad_l1_norm = torch.sum(
            torch.abs(grad),
            dim=(-2, -1),
            keepdim=True
        ) + 1e-12

        g_momentum = momentum * g_momentum + grad / grad_l1_norm

        grad_sign = torch.complex(
            g_momentum.real.sign(),
            g_momentum.imag.sign()
        )

        # minimize loss
        xt_adv = xt_adv.detach() - alpha * grad_sign

        # projection to L_inf ball
        delta = xt_adv - xt0

        delta_real = torch.clamp(delta.real, min=-eps, max=eps)
        delta_imag = torch.clamp(delta.imag, min=-eps, max=eps)

        xt_adv = xt0 + torch.complex(delta_real, delta_imag)

    with torch.no_grad():
        Sig_eval = xt_to_sig(xt_adv)
        logits_adv = model(Sig_eval)
        output_adv = torch.softmax(logits_adv, dim=1)
        pred_idx = output_adv.argmax(dim=1)

        angle_error = angle_error_from_indices(
            pred_idx,
            true_idx_tensor,
            search_range
        ).item()

        success = min_error <= angle_error <= max_error

        delta = xt_adv - xt0

        linf = max(
            torch.max(torch.abs(delta.real)).item(),
            torch.max(torch.abs(delta.imag)).item()
        )

        mse = torch.mean(torch.abs(delta) ** 2).item()

    return (
        xt_adv,
        output_adv,
        success,
        float(angle_error),
        int(pred_idx.item()),
        float(mse),
        float(linf)
    )


def band_mim_small_angle_attack_xt(
    model,
    Xt,
    y_true,
    eps_list=(0.1, 0.5, 1.0, 2.5, 5.0),
    min_error=1.0,
    max_error=4.0,
    search_range=None,
    kappa=0.0,
    max_samples=None,
    steps=15,
    momentum=1.0,
):
    """
    支持两种输入：

    1. Xt 是 tensor:
       Xt shape = [B, N, Snap]

    2. Xt 是 list:
       Xt[i] shape = [N, Snap_i]

    返回：
    outputs_attack: list
    Sig_attack: ndarray, shape = [B, 2, N, N]
    Xt_attack: list，每个元素 shape = [N, Snap_i]
    attack_info: dict
    """
    model.eval()

    true_idx_all = label_to_index(y_true).to(device)

    if isinstance(Xt, list):
        Xt_list = Xt
    else:
        if Xt.ndim == 2:
            Xt_list = [Xt.detach().clone()]
        else:
            Xt_list = [Xt[i].detach().clone() for i in range(Xt.shape[0])]

    if max_samples is not None:
        Xt_list = Xt_list[:max_samples]
        true_idx_all = true_idx_all[:max_samples]

    adv_xt_list = []
    adv_sig_list = []
    output_list = []

    success_list = []
    angle_error_list = []
    chosen_eps_list = []
    pred_idx_list = []
    mse_list = []
    linf_list = []

    n = len(Xt_list)

    for i in range(n):
        xt0 = Xt_list[i].detach().clone().to(device)

        if xt0.ndim == 2:
            xt0 = xt0.unsqueeze(0)  # [N, Snap_i] -> [1, N, Snap_i]

        true_idx = int(true_idx_all[i].item())

        best_xt = xt0.clone().detach()
        best_sig = xt_to_sig(best_xt)
        best_output = None

        best_success = False
        best_range_score = 1e9
        best_target_score = 1e9

        best_error = None
        best_eps = None
        best_pred_idx = None
        best_mse = None
        best_linf = None

        for eps in eps_list:
            (
                xt_adv_i,
                output_i,
                success_i,
                error_i,
                pred_idx_i,
                mse_i,
                linf_i
            ) = band_mim_one_sample_xt(
                model=model,
                xt0=xt0,
                true_idx=true_idx,
                eps=float(eps),
                search_range=search_range,
                min_error=float(min_error),
                max_error=float(max_error),
                steps=steps,
                momentum=momentum,
                kappa=float(kappa),
            )

            score_i = range_score(
                error_i,
                min_error,
                max_error
            )

            if success_i:
                target_score_i = abs(error_i - max_error)

                if (not best_success) or (target_score_i < best_target_score):
                    best_success = True
                    best_target_score = target_score_i
                    best_range_score = score_i

                    best_xt = xt_adv_i.clone().detach()
                    best_sig = xt_to_sig(best_xt)
                    best_output = output_i.clone().detach()

                    best_error = float(error_i)
                    best_eps = float(eps)
                    best_pred_idx = int(pred_idx_i)
                    best_mse = float(mse_i)
                    best_linf = float(linf_i)

            else:
                if (not best_success) and (score_i < best_range_score):
                    best_range_score = score_i

                    best_xt = xt_adv_i.clone().detach()
                    best_sig = xt_to_sig(best_xt)
                    best_output = output_i.clone().detach()

                    best_error = float(error_i)
                    best_eps = float(eps)
                    best_pred_idx = int(pred_idx_i)
                    best_mse = float(mse_i)
                    best_linf = float(linf_i)

        adv_xt_list.append(best_xt.squeeze(0).cpu())
        adv_sig_list.append(best_sig.cpu())
        output_list.append(best_output.cpu())

        success_list.append(bool(best_success))
        angle_error_list.append(float(best_error))
        chosen_eps_list.append(best_eps)
        pred_idx_list.append(best_pred_idx)
        mse_list.append(best_mse)
        linf_list.append(best_linf)

        if (i + 1) % 100 == 0 or (i + 1) == n:
            print(
                f"Attacked {i + 1}/{n} | "
                f"Success Rate={np.mean(success_list):.4f} | "
                f"Mean Error={np.mean(angle_error_list):.4f}"
            )

    outputs_attack = torch.cat(output_list, dim=0).numpy().tolist()
    Sig_attack = torch.cat(adv_sig_list, dim=0).numpy()

    # Xt_attack 不能 cat，因为每个 Snap_i 不一样
    Xt_attack = [x.numpy() for x in adv_xt_list]

    attack_info = {
        "success_list": success_list,
        "angle_error_list": angle_error_list,
        "chosen_eps_list": chosen_eps_list,
        "pred_idx_list": pred_idx_list,
        "mse_list": mse_list,
        "linf_list": linf_list,
    }

    return outputs_attack, Sig_attack, Xt_attack, attack_info


# =========================
# Main
# =========================
def main():
    opt = getargs()

    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed)

    epochs = opt.epoch_num
    block = opt.block_size
    batch_size = opt.batch_size

    search_range = np.round(
        np.arange(-5.5, 5.5 + 0.1, 0.1),
        1
    )

    num_classes = len(search_range)

    output_path = "./outputs/epoch{}_batchsize{}_blocksize{}_{}".format(
        epochs,
        batch_size,
        block,
        opt.dir_name
    )

    model = ViT(
        image_size=24,
        patch_size=4,
        num_classes=num_classes,
        dim=128,
        depth=1,
        heads=2,
        mlp_dim=512,
    ).to(device)

    model.load_state_dict(
        torch.load(
            output_path + "/VIT.ckpt",
            map_location=device
        )
    )

    print("Model loaded from VIT.ckpt")
    print(f"DOA grid: {search_range[0]} to {search_range[-1]}, classes={num_classes}")

    Sig_test, Test_Labels, DOAs_Test, Xt_Test = load_data_test(
        "./Samples/data_test.mat"
    )

    # Sig_test 可以整体放到 GPU
    Sig_test = Sig_test.to(device)

    # Xt_Test 如果是 list，不能写 Xt_Test = Xt_Test.to(device)

    if opt.max_samples is not None:
        Sig_test_eval = Sig_test[:opt.max_samples]
        Xt_test_eval = Xt_Test[:opt.max_samples] if isinstance(Xt_Test, list) else Xt_Test[:opt.max_samples]
        Test_Labels_eval = Test_Labels[:opt.max_samples]
    else:
        Sig_test_eval = Sig_test
        Xt_test_eval = Xt_Test
        Test_Labels_eval = Test_Labels

    print("\nBefore attack, using saved Rx_Test:")
    evaluate_model(
        model,
        Sig_test_eval,
        Test_Labels_eval,
        search_range=search_range,
        min_error=opt.min_error,
        max_error=opt.max_error,
    )

    print("\nBefore attack, using Xt_Test -> covariance:")
    evaluate_xt_model(
        model,
        Xt_test_eval,
        Test_Labels_eval,
        search_range=search_range,
        min_error=opt.min_error,
        max_error=opt.max_error,
    )

    print(
        f"\nStart XT-domain MIM small-angle attack "
        f"(steps={opt.steps}, momentum={opt.momentum})..."
    )

    print(f"eps_list={opt.eps_list}")
    print(f"target angular band=[{opt.min_error}, {opt.max_error}] degrees")

    outputs_attack, Sig_attack, Xt_attack, attack_info = band_mim_small_angle_attack_xt(
        model=model,
        Xt=Xt_Test,
        y_true=Test_Labels,
        eps_list=opt.eps_list,
        min_error=opt.min_error,
        max_error=opt.max_error,
        search_range=search_range,
        kappa=opt.kappa,
        max_samples=opt.max_samples,
        steps=opt.steps,
        momentum=opt.momentum,
    )

    save_dir = f"./outputs/epoch{epochs}_batchsize{batch_size}_blocksize{block}_{opt.dir_name}"
    os.makedirs(save_dir, exist_ok=True)

    save_pt_path = os.path.join(
        save_dir,
        f"XT_MIM_attack_results{opt.steps}.pt"
    )

    save_mat_path = os.path.join(
        save_dir,
        f"XT_MIM_attack_results{opt.steps}.mat"
    )

    # torch 可以保存 Python list
    torch.save(
        {
            "outputs_attack": outputs_attack,
            "Sig_attack": Sig_attack,
            "Xt_attack": Xt_attack,
            "attack_info": attack_info,
        },
        save_pt_path,
    )

    # 保存到 MATLAB 时，Xt_attack 要转成 cell
    Xt_attack_cell = np.empty(
        (len(Xt_attack), 1),
        dtype=object
    )

    for i, x in enumerate(Xt_attack):
        Xt_attack_cell[i, 0] = x

    io.savemat(
        save_mat_path,
        {
            "outputs_attack": np.array(outputs_attack),
            "Sig_attack": Sig_attack,
            "Xt_attack": Xt_attack_cell,
            "success_list": np.array(attack_info["success_list"]),
            "angle_error_list": np.array(attack_info["angle_error_list"]),
            "chosen_eps_list": np.array(attack_info["chosen_eps_list"]),
            "pred_idx_list": np.array(attack_info["pred_idx_list"]),
            "mse_list": np.array(attack_info["mse_list"], dtype=float),
            "linf_list": np.array(attack_info["linf_list"], dtype=float),
        },
    )

    print("\nSaved:")
    print(save_pt_path)
    print(save_mat_path)

    print("\nAfter XT-domain MIM attack evaluation:")

    Sig_attack_tensor = torch.tensor(
        Sig_attack,
        dtype=torch.float32,
        device=device
    )

    evaluate_model(
        model,
        Sig_attack_tensor,
        Test_Labels_eval,
        search_range=search_range,
        min_error=opt.min_error,
        max_error=opt.max_error,
    )

    # =========================
    # Plot examples
    # =========================
    fig, axes = plt.subplots(2, 6, figsize=(18, 6))
    fig.suptitle("XT-domain MIM Small-Angle Attack", fontsize=16, weight="bold")

    true_idx_all = label_to_index(Test_Labels_eval).cpu().numpy()
    n_plot = min(12, len(true_idx_all))
    index = np.arange(n_plot)

    for k, ax in enumerate(axes.flat):
        if k >= n_plot:
            ax.axis("off")
            continue

        sample_id = int(index[k])
        true_idx = int(true_idx_all[sample_id])
        true_angle = search_range[true_idx]

        pred_idx = attack_info["pred_idx_list"][sample_id]
        pred_angle = search_range[pred_idx]

        err = attack_info["angle_error_list"][sample_id]
        eps = attack_info["chosen_eps_list"][sample_id]
        ok = attack_info["success_list"][sample_id]

        ax.plot(
            search_range,
            outputs_attack[sample_id],
            label="XT-MIM",
            color="green"
        )

        ax.axvline(
            x=true_angle,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label="True"
        )

        ax.axvline(
            x=pred_angle,
            color="purple",
            linestyle=":",
            linewidth=1.5,
            label="Pred"
        )

        ax.axvspan(
            true_angle - opt.max_error,
            true_angle - opt.min_error,
            alpha=0.15,
            color="orange"
        )

        ax.axvspan(
            true_angle + opt.min_error,
            true_angle + opt.max_error,
            alpha=0.15,
            color="orange",
            label="Allowed band"
        )

        ax.set_title(
            f"True={true_angle:.1f}°, Pred={pred_angle:.1f}°, Err={err:.1f}°\n"
            f"eps={eps}, ok={ok}",
            fontsize=9,
        )

        ax.set_xlabel("Angle (°)", fontsize=10, labelpad=3)
        ax.set_ylabel("Net Output", fontsize=10, labelpad=1)

        ax.tick_params(
            axis="x",
            direction="out",
            length=2,
            width=1.0,
            labelsize=8,
            pad=3
        )

        ax.tick_params(
            axis="y",
            direction="out",
            length=2,
            width=1.0,
            labelsize=8,
            pad=1
        )

        ax.legend(fontsize=7)

    plt.tight_layout()
    plt.show(block=True)


if __name__ == "__main__":
    main()