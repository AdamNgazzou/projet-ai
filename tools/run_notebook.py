"""Execute a notebook cell by cell, printing each cell's run time (dev helper).

Usage: python tools/run_notebook.py energy_forecasting.ipynb
The executed notebook (with outputs) is saved in place after every cell.
"""
import sys
import time

import nbformat
from nbclient import NotebookClient

path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=-1, kernel_name="python3", resources={"metadata": {"path": "."}})
start = time.time()
with client.setup_kernel():
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        t0 = time.time()
        client.execute_cell(cell, i)
        first_line = cell.source.strip().splitlines()[0][:70] if cell.source.strip() else ""
        print(f"cell {i:3d} {time.time() - t0:7.1f}s  {first_line}", flush=True)
        nbformat.write(nb, path)
print(f"TOTAL {(time.time() - start) / 60:.1f} min", flush=True)
