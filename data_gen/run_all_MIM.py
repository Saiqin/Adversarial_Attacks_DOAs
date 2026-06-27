import subprocess
import sys
import argparse
import time
import os


def run_all_steps(script_name, steps, extra_args):
    """
    外部调用 XT_MIM_attack.py，
    自动依次运行多个 MIM steps。
    """

    # 关键：让子进程不弹出 matplotlib 图形窗口
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    for step in steps:
        print("\n" + "=" * 70)
        print(f"Start running steps = {step}")
        print("=" * 70)

        cmd = [
            sys.executable,
            script_name,
            "--steps",      # MIM 代码里一般是 --steps，不是 --step
            str(step),
        ]

        cmd += extra_args

        print("Running command:")
        print(" ".join(cmd))

        start_time = time.time()

        try:
            subprocess.run(
                cmd,
                check=True,
                env=env
            )
        except subprocess.CalledProcessError as e:
            print(f"\nError happened when running steps = {step}")
            print(e)
            break

        end_time = time.time()
        print(f"\nFinished steps = {step}")
        print(f"Time used: {(end_time - start_time):.2f} seconds")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--script",
        type=str,
        default="XT_MIM_attack.py",
        help="The Python attack script to run."
    )

    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[2,4,6, 8,10],
        help="List of MIM steps to run."
    )

    args, extra_args = parser.parse_known_args()

    run_all_steps(
        script_name=args.script,
        steps=args.steps,
        extra_args=extra_args
    )


if __name__ == "__main__":
    main()