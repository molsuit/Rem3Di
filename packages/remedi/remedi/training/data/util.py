import torch


def worker_init_fn(_worker_id: int) -> None:
    # Runtime equivalent of OMP_NUM_THREADS=1 — env vars are read at
    # library-init, which is too late for the already-forked worker.
    torch.set_num_threads(1)
    # Seeding is torch's job: it seeds every worker from the loader's base
    # seed, and nothing in the workers draws from numpy's or Python's global
    # generators.
