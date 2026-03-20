import subprocess
import sys


def run_step(script_name: str) -> None:
    print(f"\n=== Running {script_name} ===")
    result = subprocess.run([sys.executable, script_name], check=False)
    if result.returncode != 0:
        raise SystemExit(f"{script_name} failed with exit code {result.returncode}")


if __name__ == "__main__":
    run_step("task3_feature_maps.py")
    run_step("task4_shap_explanation.py")
    print("\nAll tasks completed. Check the output folder for generated files.")
