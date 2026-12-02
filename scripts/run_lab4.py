"""Воспроизвести результаты ЛР 4 и при необходимости выполнить её ноутбук."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-notebook", action="store_true", help="Также выполнить и сохранить ноутбук")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.execute_notebook:
        import nbformat
        from nbclient import NotebookClient

        path = root / "notebooks/lab4.ipynb"
        notebook = nbformat.read(path, as_version=4)
        NotebookClient(notebook, timeout=300, kernel_name="python3",
                       resources={"metadata": {"path": str(root)}}).execute()
        nbformat.write(notebook, path)
    else:
        from forecast_lab.experiment import run
        from forecast_lab.plotting import save_figures

        metrics = run(root)
        save_figures(metrics, root / "results/lab4")
        for method, row in metrics["overall"].items():
            print(f"{method}: F1 = {row['f1']:.4f}, точных графов {row['n_exact']}/{row['n']}")


if __name__ == "__main__":
    main()
