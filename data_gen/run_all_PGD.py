import subprocess
import sys
import argparse
import time
import os


def run_all_steps(script_name, steps, extra_args):
    """
    外部调用 XT_PGD_attack.py，
    自动依次运行多个 PGD step。
    """

    # 关键：让子进程不弹出 matplotlib 图形窗口
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    for step in steps:
        print("\n" + "=" * 70)
        print(f"Start running step = {step}")
        print("=" * 70)

        cmd = [
            sys.executable,
            script_name,
            "--step",
            str(step),
        ]

        # 额外参数会原样传给 XT_PGD_attack.py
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
            print(f"\nError happened when running step = {step}")
            print(e)
            break

        end_time = time.time()
        print(f"\nFinished step = {step}")
        print(f"Time used: {(end_time - start_time):.2f} seconds")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--script",
        type=str,
        default="XT_PGD_attack.py",
        help="The Python attack script to run."
    )

    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[2,4, 6, 8,10],
        help="List of PGD steps to run."
    )

    args, extra_args = parser.parse_known_args()

    run_all_steps(
        script_name=args.script,
        steps=args.steps,
        extra_args=extra_args
    )


if __name__ == "__main__":
    main()