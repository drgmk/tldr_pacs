"""Execute notebooks in place using jupyter_client (no nbconvert/nbformat needed).

Runs each code cell in a fresh kernel (the current Python), stores outputs back
into the .ipynb JSON, and stops a notebook at its first error (reporting which
cell failed).  Markdown cells and the bootstrap cell are passed through.

Usage:
    python run_notebooks.py notebooks/foo.ipynb [more.ipynb ...] [--timeout 600]
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
from pathlib import Path

from jupyter_client.manager import KernelManager


def _run_cell(kc, code: str, timeout: float):
    msg_id = kc.execute(code, allow_stdin=False, store_history=False)
    outputs, exec_count, errored = [], None, False
    while True:
        try:
            msg = kc.get_iopub_msg(timeout=timeout)
        except queue.Empty:
            raise TimeoutError("cell exceeded timeout")
        if msg.get("parent_header", {}).get("msg_id") != msg_id:
            continue
        mt, content = msg["msg_type"], msg["content"]
        if mt == "status":
            if content["execution_state"] == "idle":
                break
        elif mt == "stream":
            outputs.append({"output_type": "stream",
                            "name": content["name"], "text": content["text"]})
        elif mt == "execute_result":
            exec_count = content.get("execution_count")
            outputs.append({"output_type": "execute_result",
                            "data": content["data"],
                            "metadata": content.get("metadata", {}),
                            "execution_count": exec_count})
        elif mt == "display_data":
            outputs.append({"output_type": "display_data",
                            "data": content["data"],
                            "metadata": content.get("metadata", {})})
        elif mt == "error":
            errored = True
            outputs.append({"output_type": "error",
                            "ename": content["ename"],
                            "evalue": content["evalue"],
                            "traceback": content["traceback"]})
    return outputs, exec_count, errored


def run_notebook(path: Path, timeout: float) -> tuple[bool, str]:
    nb = json.loads(path.read_text())
    km = KernelManager()
    km.kernel_cmd = [sys.executable, "-m", "ipykernel_launcher",
                     "-f", "{connection_file}"]
    km.start_kernel(cwd=str(path.parent))
    kc = km.client()
    kc.start_channels()
    try:
        kc.wait_for_ready(timeout=60)
        n = 0
        for cell in nb["cells"]:
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell["source"])
            if not src.strip():
                cell["outputs"], cell["execution_count"] = [], None
                continue
            n += 1
            try:
                outputs, _, errored = _run_cell(kc, src, timeout)
            except TimeoutError as exc:
                cell["outputs"] = [{"output_type": "error", "ename": "Timeout",
                                    "evalue": str(exc), "traceback": [str(exc)]}]
                cell["execution_count"] = n
                path.write_text(json.dumps(nb, indent=1) + "\n")
                return False, f"TIMEOUT at code cell {n}"
            cell["outputs"] = outputs
            cell["execution_count"] = n
            if errored:
                err = next((o for o in outputs if o["output_type"] == "error"), {})
                path.write_text(json.dumps(nb, indent=1) + "\n")
                return False, f"ERROR at code cell {n}: {err.get('ename')}: {err.get('evalue')}"
        path.write_text(json.dumps(nb, indent=1) + "\n")
        return True, f"OK ({n} code cells)"
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("notebooks", nargs="+")
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="per-cell timeout in seconds")
    args = ap.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")

    results = []
    for p in args.notebooks:
        path = Path(p)
        print(f"=== executing {path} ===", flush=True)
        try:
            ok, msg = run_notebook(path, args.timeout)
        except Exception as exc:  # noqa: BLE001
            ok, msg = False, f"KERNEL/EXEC FAILURE: {exc!r}"
        print(f"    {msg}", flush=True)
        results.append((path.name, ok, msg))

    print("\n==== SUMMARY ====")
    for name, ok, msg in results:
        print(f"  [{'OK ' if ok else 'FAIL'}] {name:34s} {msg}")


if __name__ == "__main__":
    main()
