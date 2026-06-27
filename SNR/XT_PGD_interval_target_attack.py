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

    # XT-domain PGD attack hyperparameters
    # eps is applied to the real and imaginary parts of Xt.
    parser.add_argument("--eps_list", type=float, nargs="+",
                        default=[0.01, 0.1, 0.5, 1, 2, 3])
    parser.add_argument("--min_error", type=float, default=1.0)
    parser.add_argument("--max_error", type=float, default=4.0)
    # 攻击不要只停在 min_error=1° 附近，而是把目标放在区间内部。
    # None 表示默认取区间中心，例如 [1,4] -> 2.5°。
    parser.add_argument("--target_error", type=float, default=None)
    parser.add_argument("--step", type=int, default=6)
    parser.add_argument("--kappa", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)

    return parser.parse_args()


# =========================
# Load data
# =========================
def load_data_test(filename):
    data_contents = io.loadmat(filename)

    Rx_Test = data_contents["Rx_Test"]
    Test_Labels = data_contents["Test_Labels"]
    DOAs_Test = data_contents["DOAs_Test"]
    Xt_Test = data_contents["Xt_Test"]

    # Rx and Xt are complex-valued.
    Rx_Test = torch.from_numpy(Rx_Test).to(torch.complex64)
    Xt_Test = torch.from_numpy(Xt_Test).to(torch.complex64)

    Test_Labels = torch.from_numpy(Test_Labels).float()
    DOAs_Test = torch.from_numpy(DOAs_Test).float()

    # Original covariance input for clean evaluation
    Sig_test = torch.stack([Rx_Test.real, Rx_Test.imag], dim=1).float()

    return Sig_test, Test_Labels, DOAs_Test, Xt_Test


# =========================
# Convert Xt to covariance-model input
# =========================
def xt_to_sig(Xt):
    """
    Convert original received signal Xt to the ViT covariance input.

    Xt: complex tensor, shape [B, N, Snap]
    return Sig: real tensor, shape [B, 2, N, N]

    This matches the MATLAB preprocessing:
        R = X * X' / Snap
        R = R / (norm(R, 'fro') + 1e-8)
        Sig = [real(R), imag(R)]
    """
    snap = Xt.shape[-1]
    Rx = Xt @ Xt.conj().transpose(-1, -2) / snap

    fro_norm = torch.linalg.norm(Rx, ord="fro", dim=(-2, -1), keepdim=True)
    Rx = Rx / (fro_norm + 1e-8)

    Sig = torch.stack([Rx.real, Rx.imag], dim=1).float()
    return Sig


# =========================
# Helper functions
# =========================
def label_to_index(labels):
    if labels.ndim == 2:
        return labels.argmax(dim=1).long()
    return labels.long()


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


def get_allowed_indices(true_idx, search_range, min_error=1.0, max_error=3.0):
    true_idx = int(true_idx)
    sr = np.asarray(search_range, dtype=float)
    true_angle = sr[true_idx]
    err = np.abs(sr - true_angle)
    allowed = np.where((err >= min_error) & (err <= max_error))[0].tolist()
    return allowed


def choose_band_target_index(true_idx, search_range, min_error=1.0, max_error=4.0, target_error=None):
    """
    Choose a concrete target class inside the angular error interval [min_error, max_error].

    Why this is needed:
        The old band_margin_loss only requires any allowed class to beat outside classes.
        Once the prediction reaches about min_error, e.g. 1 degree, the loss can become 0,
        so PGD stops pushing the sample deeper into the interval.

    This function chooses a target inside the interval. By default, it uses the interval
    center, e.g. [1, 4] -> 2.5 degrees, so the attack will not stop at 1 degree.
    """
    true_idx = int(true_idx)
    sr = np.asarray(search_range, dtype=float)
    true_angle = sr[true_idx]

    if target_error is None:
        target_error = 0.5 * (float(min_error) + float(max_error))
    target_error = float(np.clip(target_error, min_error, max_error))

    # First try the two symmetric targets: true_angle + target_error and true_angle - target_error.
    # Keep only the targets that are actually inside the search grid and inside [min_error, max_error].
    candidates = []
    for target_angle in (true_angle + target_error, true_angle - target_error):
        idx = int(np.argmin(np.abs(sr - target_angle)))
        actual_error = abs(sr[idx] - true_angle)
        if min_error <= actual_error <= max_error:
            candidates.append(idx)

    if len(candidates) > 0:
        # Prefer the candidate whose actual grid error is closest to target_error.
        return min(candidates, key=lambda idx: abs(abs(sr[idx] - true_angle) - target_error))

    # Fallback: if the center target is out of the valid angle grid, choose any allowed
    # index whose error is closest to target_error.
    allowed = get_allowed_indices(true_idx, search_range, min_error, max_error)
    if len(allowed) == 0:
        raise ValueError("No valid target index in [min_error, max_error]. Check search_range.")

    return min(allowed, key=lambda idx: abs(abs(sr[idx] - true_angle) - target_error))


def band_margin_loss(logits, allowed_idx, kappa=0.0):
    """
    Targeted band loss.

    Minimize:
        max_outside_logit - max_inside_logit + kappa

    If the loss becomes 0, the largest logit is inside the allowed intra-beam band.
    """
    if len(allowed_idx) == 0:
        raise ValueError("allowed_idx is empty. Check min_error, max_error, and search_range.")

    allowed_idx = torch.tensor(allowed_idx, device=logits.device, dtype=torch.long)

    inside_logits = logits[:, allowed_idx]
    max_inside = inside_logits.max(dim=1).values

    mask = torch.ones_like(logits, dtype=torch.bool)
    mask[:, allowed_idx] = False
    max_outside = logits.masked_fill(~mask, -1e9).max(dim=1).values

    return F.relu(max_outside - max_inside + kappa).mean()


def evaluate_model(model, Sig, labels, search_range, min_error=1.0, max_error=3.0):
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
        micro_f1 = f1_score(true_np, pred_np, average="micro", zero_division=0)
        macro_f1 = f1_score(true_np, pred_np, average="macro", zero_division=0)

    print(f"Accuracy: {acc:.4f}")
    print(f"Micro F1-score: {micro_f1:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"Intra-beam success rate: {success_rate:.4f}")
    print(f"Mean angle error: {angle_error.float().mean().item():.4f} degrees")

    return outputs.cpu().numpy().tolist(), loss.item(), acc, micro_f1, macro_f1


def evaluate_xt_model(model, Xt, labels, search_range, min_error=1.0, max_error=3.0):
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
# XT-domain PGD attack
# =========================
def band_pgd_one_sample_xt(
    model,
    xt0,
    true_idx,
    eps,
    search_range,
    min_error,
    max_error,
    steps=10,       # 迭代步数
    alpha=None,     # 每一步的步长
    kappa=0.0,
    target_error=None,
):
    """
    XT域多步 PGD 攻击：通过小步长多次迭代，穿透 Xt -> Rx 的非线性映射，精准落入目标波束带。
    """
    model.eval()
    if alpha is None:
        alpha = float(eps) / 4.0  # 默认步长设定为总 eps 的四分之一

    xt0 = xt0.detach().clone().to(device)
    true_idx_tensor = torch.tensor([int(true_idx)], device=device, dtype=torch.long)

    # 关键修改：不再只用 allowed_idx 的 max-inside loss，
    # 而是选择 [min_error, max_error] 区间内部的一个具体 target class。
    # 默认 target_error = 区间中心，例如 [1,4] -> 2.5°。
    target_idx = choose_band_target_index(
        true_idx=true_idx,
        search_range=search_range,
        min_error=min_error,
        max_error=max_error,
        target_error=target_error,
    )
    target_idx_tensor = torch.tensor([int(target_idx)], device=device, dtype=torch.long)

    # 引入微弱的随机初始化，帮助跳出局部极值（可选）
    xt_adv = xt0.detach().clone()
    
    # 开始多步迭代
    for _ in range(steps):
        xt_adv.requires_grad_(True)
        Sig_adv = xt_to_sig(xt_adv)
        logits = model(Sig_adv)

        # 关键修改：targeted interval loss。
        # 这样 PGD 的目标是区间内部的 target class，而不是刚到 1° 就停止。
        loss = F.cross_entropy(logits, target_idx_tensor)

        model.zero_grad()
        if xt_adv.grad is not None:
            xt_adv.grad.zero_()
        loss.backward()

        grad = xt_adv.grad.detach()
        grad_sign = torch.complex(grad.real.sign(), grad.imag.sign())

        # 梯度下降：因为我们在 minimize loss
        xt_adv = xt_adv.detach() - alpha * grad_sign

        # 【核心步骤】投影算子 (Projection)：限制扰动在绝对的 L_inf 范数球内
        delta = xt_adv - xt0
        delta_real = torch.clamp(delta.real, min=-eps, max=eps)
        delta_imag = torch.clamp(delta.imag, min=-eps, max=eps)
        xt_adv = xt0 + torch.complex(delta_real, delta_imag)

    # 最终结果评估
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

    return xt_adv, output_adv, success, float(angle_error), int(pred_idx.item()), float(mse), float(linf)

def band_pgd_small_angle_attack_xt(
    model,
    Xt,
    y_true,
    eps_list=(0.1, 0.5, 1.0, 2.5, 5.0),
    min_error=1.0,
    max_error=4.0,
    search_range=None,
    kappa=0.0,
    max_samples=None,
    steps=15, # 迭代步数
    target_error=None,
):
    model.eval()
    Xt = Xt.detach().clone().to(device)
    true_idx_all = label_to_index(y_true).to(device)

    if max_samples is not None:
        Xt = Xt[:max_samples]
        true_idx_all = true_idx_all[:max_samples]

    adv_xt_list, adv_sig_list, output_list = [], [], []
    success_list, angle_error_list, chosen_eps_list = [], [], []
    pred_idx_list, mse_list, linf_list = [], [], []

    n = Xt.shape[0]
    desired_error = 0.5 * (float(min_error) + float(max_error)) if target_error is None else float(target_error)
    desired_error = float(np.clip(desired_error, min_error, max_error))

    for i in range(n):
        xt0 = Xt[i:i + 1]
        true_idx = int(true_idx_all[i].item())

        best_xt = xt0.clone().detach()
        best_sig = xt_to_sig(best_xt)
        best_output = None
        best_success = False
        best_range_score = 1e9
        best_target_score = 1e9
        best_eps, best_pred_idx, best_mse, best_linf = None, None, None, None

        for eps in eps_list:
            # 调用升级后的多步 PGD 核心函数
            xt_adv_i, output_i, success_i, error_i, pred_idx_i, mse_i, linf_i = band_pgd_one_sample_xt(
                model=model,
                xt0=xt0,
                true_idx=true_idx,
                eps=float(eps),
                search_range=search_range,
                min_error=float(min_error),
                max_error=float(max_error),
                steps=steps,
                kappa=float(kappa),
                target_error=desired_error,
            )

            score_i = range_score(error_i, min_error, max_error)

            if success_i:
                # 选择更靠近区间内部目标误差的结果，而不是永远偏向 max_error 或 min_error。
                target_score_i = abs(error_i - desired_error)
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

        adv_xt_list.append(best_xt.cpu())
        adv_sig_list.append(best_sig.cpu())
        output_list.append(best_output.cpu())
        success_list.append(bool(best_success))
        angle_error_list.append(float(best_error))
        chosen_eps_list.append(best_eps)
        pred_idx_list.append(best_pred_idx)
        mse_list.append(best_mse)
        linf_list.append(best_linf)

        if (i + 1) % 100 == 0 or (i + 1) == n:
            print(f"Attacked {i + 1}/{n} | Success Rate={np.mean(success_list):.4f} | Mean Error={np.mean(angle_error_list):.4f}")

    return torch.cat(output_list, dim=0).numpy().tolist(), torch.cat(adv_sig_list, dim=0).numpy(), torch.cat(adv_xt_list, dim=0).numpy(), {
        "success_list": success_list, "angle_error_list": angle_error_list, "chosen_eps_list": chosen_eps_list,
        "pred_idx_list": pred_idx_list, "mse_list": mse_list, "linf_list": linf_list
    }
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
    step = opt.step

    search_range = np.round(np.arange(-5.5, 5.5 + 0.1, 0.1), 1)
    num_classes = len(search_range)

    output_path = "./outputs/epoch{}_batchsize{}_blocksize{}_{}".format(
        epochs, batch_size, block, opt.dir_name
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

    model.load_state_dict(torch.load(output_path + "/VIT.ckpt", map_location=device))
    print("Model loaded from VIT.ckpt")
    print(f"DOA grid: {search_range[0]} to {search_range[-1]}, classes={num_classes}")

    Sig_test, Test_Labels, DOAs_Test, Xt_Test = load_data_test("./Samples/data_test.mat")
    Sig_test = Sig_test.to(device)
    Xt_Test = Xt_Test.to(device)

    if opt.max_samples is not None:
        Sig_test_eval = Sig_test[:opt.max_samples]
        Xt_test_eval = Xt_Test[:opt.max_samples]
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

    print("\nStart XT-domain PGD small-angle attack...")
    print(f"eps_list={opt.eps_list}")
    print(f"target angular band=[{opt.min_error}, {opt.max_error}] degrees")
    if opt.target_error is None:
        print(f"target error inside band={(opt.min_error + opt.max_error) / 2:.2f} degrees (band center)")
    else:
        print(f"target error inside band={opt.target_error:.2f} degrees")

    print("\nStart XT-domain PGD small-angle attack...")
    outputs_attack, Sig_attack, Xt_attack, attack_info = band_pgd_small_angle_attack_xt(
        model=model,
        Xt=Xt_Test,
        y_true=Test_Labels,
        eps_list=opt.eps_list,
        min_error=opt.min_error,
        max_error=opt.max_error,
        search_range=search_range,
        kappa=opt.kappa,
        max_samples=opt.max_samples,
        steps=step,
        target_error=opt.target_error
    )

    save_dir = f"./outputs/epoch{epochs}_batchsize{batch_size}_blocksize{block}_{opt.dir_name}"
    save_pt_path = os.path.join(save_dir, f"XT_PGD_attack_results{step}.pt")
    save_mat_path = os.path.join(save_dir, f"XT_PGD_attack_results{step}.mat")

    torch.save(
        {
            "outputs_attack": outputs_attack,
            "Sig_attack": Sig_attack,
            "Xt_attack": Xt_attack,
            "attack_info": attack_info,
        },
        save_pt_path,
    )

    io.savemat(
        save_mat_path,
        {
            "outputs_attack": np.array(outputs_attack),
            "Sig_attack": Sig_attack,
            "Xt_attack": Xt_attack,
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

    print("\nAfter XT-domain PGD attack evaluation:")
    Sig_attack_tensor = torch.tensor(Sig_attack, dtype=torch.float32, device=device)
    evaluate_model(
        model,
        Sig_attack_tensor,
        Test_Labels_eval,
        search_range=search_range,
        min_error=opt.min_error,
        max_error=opt.max_error,
    )

    # Plot examples
    fig, axes = plt.subplots(2, 6, figsize=(18, 6))
    fig.suptitle("XT-domain PGD Small-Angle Attack", fontsize=16, weight="bold")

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

        ax.plot(search_range, outputs_attack[sample_id], label="XT-PGD", color="green")
        ax.axvline(x=true_angle, color="red", linestyle="--", linewidth=1.5, label="True")
        ax.axvline(x=pred_angle, color="purple", linestyle=":", linewidth=1.5, label="Pred")
        ax.axvspan(true_angle - opt.max_error, true_angle - opt.min_error, alpha=0.15, color="orange")
        ax.axvspan(true_angle + opt.min_error, true_angle + opt.max_error, alpha=0.15, color="orange", label="Allowed band")

        ax.set_title(
            f"True={true_angle:.1f}°, Pred={pred_angle:.1f}°, Err={err:.1f}°\n"
            f"eps={eps}, ok={ok}",
            fontsize=9,
        )
        ax.set_xlabel("Angle (°)", fontsize=10, labelpad=3)
        ax.set_ylabel("Net Output", fontsize=10, labelpad=1)
        ax.tick_params(axis="x", direction="out", length=2, width=1.0, labelsize=8, pad=3)
        ax.tick_params(axis="y", direction="out", length=2, width=1.0, labelsize=8, pad=1)
        ax.legend(fontsize=7)

    plt.tight_layout()
    plt.show(block=True)


if __name__ == "__main__":
    main()
