import subprocess
import sys
import argparse
import time
import os
import csv
import scipy.io as io


def run_all_steps_and_eps(script_name, steps, eps_values, extra_args, save_time_path):
    """
    外部调用攻击脚本，自动遍历 step 和 eps，
    并保存每次运行时间。
    """

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"   # 不弹出 matplotlib 图形窗口

    time_records = []

    total_start_time = time.time()

    for step in steps:
        for eps in eps_values:

            print("\n" + "=" * 80)
            print(f"Start running: step = {step}, eps = {eps}")
            print("=" * 80)

            cmd = [
                sys.executable,
                script_name,
                "--step",          # PGD 用 --step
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
                print(f"\nError happened when running step={step}, eps={eps}")
                print(e)

            end_time = time.time()
            elapsed_time = end_time - start_time

            print(f"\nFinished step={step}, eps={eps}")
            print(f"Time used: {elapsed_time:.2f} seconds")

            time_records.append({
                "step": step,
                "eps": eps,
                "time_seconds": elapsed_time,
                "time_minutes": elapsed_time / 60,
                "success": success,
                "error_msg": error_msg,
            })

            # 如果出错就停止；如果你想继续跑后面的，把下面两行删掉
            if not success:
                break

        if not success:
            break

    total_end_time = time.time()
    total_time = total_end_time - total_start_time

    print("\n" + "=" * 80)
    print(f"Total time: {total_time:.2f} seconds = {total_time/60:.2f} minutes")
    print("=" * 80)

    # =========================
    # Save time records as CSV
    # =========================
    os.makedirs(save_time_path, exist_ok=True)

    csv_path = os.path.join(save_time_path, "running_time_summary.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "step",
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

    # =========================
    # Save time records as MAT
    # =========================
    mat_path = os.path.join(save_time_path, "running_time_summary.mat")

    step_array = [r["step"] for r in time_records]
    eps_array = [r["eps"] for r in time_records]
    time_seconds_array = [r["time_seconds"] for r in time_records]
    time_minutes_array = [r["time_minutes"] for r in time_records]
    success_array = [r["success"] for r in time_records]

    io.savemat(
        mat_path,
        {
            "steps": step_array,
            "eps_values": eps_array,
            "time_seconds": time_seconds_array,
            "time_minutes": time_minutes_array,
            "success": success_array,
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
        default="XT_PGD_attack - 副本.py",
        help="The Python attack script to run."
    )

    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[2, 4, 6, 8, 10],
        help="List of PGD steps to run."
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