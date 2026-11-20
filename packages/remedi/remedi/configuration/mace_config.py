from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from e3nn.o3 import Irreps
from pydantic import PrivateAttr

from remedi.configuration.config_utils import StrictBaseModel
from remedi.model.featurizer.export_format import (
    FeaturizerExport,
    read_featurizer_export,
)
from remedi.utils.model_utils import concatenate_irreps, irreps_from_text

if TYPE_CHECKING:
    from remedi.model.featurizer import MaceFeaturizer


class MaceConfig(StrictBaseModel):
    """The MACE model whose node features describe the atoms, and how to run it.

    `model_path` is an exported featurizer directory (`featurizer.yaml` and
    `weights.pt`, written by `scripts/export_mace_featurizer.py`). Its cutoff and
    irreps are read from the yaml without loading weights; `build_featurizer`
    loads the weights on `device`, so `device` may still be changed after
    validation (e.g. to run a checkpoint on another machine). `enable_cueq`:
    cuequivariance's CUDA kernels on CUDA devices (else, and on the CPU, its naive
    method). Whether the featurizer is compiled is a run setting, not part of the
    model: the pretraining script compiles it with the encoder and decoder
    (`CompileConfig.enabled`).
    """

    model_path: Path
    device: str = "cuda"
    dtype: Literal["float32", "float64"] = "float64"
    enable_cueq: bool = True

    _export: FeaturizerExport | None = PrivateAttr(default=None)

    @property
    def torch_dtype(self) -> torch.dtype:
        return torch.float64 if self.dtype == "float64" else torch.float32

    @property
    def uses_kernels(self) -> bool:
        """cuequivariance's kernels are CUDA-only."""
        return self.enable_cueq and torch.device(self.device).type == "cuda"

    @property
    def export(self) -> FeaturizerExport:
        """The exported featurizer's configuration (read once)."""
        if self._export is None:
            self._export = read_featurizer_export(self.model_path)
        return self._export

    @property
    def r_max(self) -> float:
        """The model's cutoff in Angstrom: the cutoff of the batches' neighbour lists
        (``MoleculeCollator``)."""
        return self.export.r_max

    def get_irrep_signature(self) -> Irreps:
        """The irreps of the full node features: every layer's, concatenated."""
        return concatenate_irreps(self.get_per_layer_irreps())

    def get_per_layer_irreps(self) -> list[Irreps]:
        """The irreps each MACE message-passing layer (product stack) emits, in
        order. The full node features are their concatenation; per-layer access is
        for consumers that use a subset of the layers."""
        return [irreps_from_text(irreps) for irreps in self.export.per_layer_irreps]

    def build_featurizer(self) -> MaceFeaturizer:
        """The node-feature model (``remedi.model.featurizer``) on ``device``,
        eager (``compile_features`` compiles it)."""
        from remedi.model.featurizer import load_featurizer

        return load_featurizer(
            self.model_path,
            device=torch.device(self.device),
            dtype=self.torch_dtype,
            use_kernels=self.uses_kernels,
        )
