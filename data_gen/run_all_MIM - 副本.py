import subprocess
import sys
import argparse
import time
import os
import csv
import scipy.io as io
import numpy as np


def run_all_steps_and_eps(script_name, steps, eps_values, extra_args, save_time_path):
    """
    外部调用 MIM 攻击脚本，自动遍历 steps 和 eps，
    并保存每次运行时间。
    """

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"   # 不弹出 matplotlib 图形窗口

    time_records = []

    num_steps = len(steps)
    num_eps = len(eps_values)

    time_seconds_matrix = np.full((num_steps, num_eps), np.nan)
    time_minutes_matrix = np.full((num_steps, num_eps), np.nan)
    success_matrix = np.zeros((num_steps, num_eps), dtype=bool)

    total_start_time = time.time()

    for s_idx, step in enumerate(steps):
        for e_idx, eps in enumerate(eps_values):

            print("\n" + "=" * 80)
            print(f"Start running MIM: steps = {step}, eps = {eps}")
            print("=" * 80)

            cmd = [
                sys.executable,
                script_name,
                "--steps",       # MIM 用 --steps
                str(step),
                "--eps_list",
                str(eps),
            ]

            cmd += extra_args

            print("Running command:")
            print(" ".join(cmd))

            start_time = time.time()

            success = True
            error_msg = ""

            try:
                subprocess.run(
                    cmd,
                    check=True,
                    env=env
                )

            except subprocess.CalledProcessError as e:
                success = False
                error_msg = str(e)
                print(f"\nError happened when running MIM steps={step}, eps={eps}")
                print(e)

            end_time = time.time()
            elapsed_time = end_time - start_time

            print(f"\nFinished MIM steps={step}, eps={eps}")
            print(f"Time used: {elapsed_time:.2f} seconds")

            time_records.append({
                "method": "MIM",
                "steps": step,
                "eps": eps,
                "time_seconds": elapsed_time,
                "time_minutes": elapsed_time / 60,
                "success": success,
                "error_msg": error_msg,
            })

            time_seconds_matrix[s_idx, e_idx] = elapsed_time
            time_minutes_matrix[s_idx, e_idx] = elapsed_time / 60
            success_matrix[s_idx, e_idx] = success

            # 如果出错就停止；如果你想出错后继续跑，把下面两行删掉
            if not success:
                break

        if not success:
            break

    total_end_time = time.time()
    total_time = total_end_time - total_start_time

    print("\n" + "=" * 80)
    print(f"Total MIM time: {total_time:.2f} seconds = {total_time / 60:.2f} minutes")
    print("=" * 80)

    # =========================
    # Save time records
    # =========================
    os.makedirs(save_time_path, exist_ok=True)

    csv_path = os.path.join(save_time_path, "MIM_running_time_summary.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "steps",
                "eps",
                "time_seconds",
                "time_minutes",
                "success",
                "error_msg"
            ]
        )

        writer.writeheader()

        for row in time_records:
            writer.writerow(row)

    print(f"Saved time CSV: {csv_path}")

    mat_path = os.path.join(save_time_path, "MIM_running_time_summary.mat")

    io.savemat(
        mat_path,
        {
            "method": "MIM",
            "steps": np.array(steps),
            "eps_values": np.array(eps_values),
            "time_seconds_matrix": time_seconds_matrix,
            "time_minutes_matrix": time_minutes_matrix,
            "success_matrix": success_matrix,
            "total_time_seconds": total_time,
            "total_time_minutes": total_time / 60,
        }
    )

    print(f"Saved time MAT: {mat_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--script",
        type=str,
        default="XT_MIM_attack - 副本.py",
        help="The Python MIM attack script to run."
    )

    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[12,14,16,18,20,22,24,26,28,30],
        help="List of MIM steps to run."
    )

    parser.add_argument(
        "--eps_values",
        type=float,
        nargs="+",
        default=[0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1, 2, 3],
        help="List of eps values to sweep."
    )

    parser.add_argument(
        "--save_time_path",
        type=str,
        default="./outputs/epoch100_batchsize200_blocksize10_Test",
        help="Path to save running time summary."
    )

    args, extra_args = parser.parse_known_args()

    run_all_steps_and_eps(
        script_name=args.script,
        steps=args.steps,
        eps_values=args.eps_values,
        extra_args=extra_args,
        save_time_path=args.save_time_path
    )


if __name__ == "__main__":
    main()