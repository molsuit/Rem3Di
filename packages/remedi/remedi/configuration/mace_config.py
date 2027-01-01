from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from e3nn.o3 import Irreps
from pydantic import PrivateAttr

from remedi.model.featurizer.export_format import (
    FeaturizerExport,
    FeaturizerState,
    read_featurizer_export,
    read_featurizer_state,
)
from remedi.utils.model_utils import irreps_from_text
from remedi_data.config_models import StrictModel

if TYPE_CHECKING:
    from remedi.model.featurizer import MaceFeaturizer


class MaceConfig(StrictModel):
    """The MACE model whose node features describe the atoms, and how to run it.

    `model_path` points to a portable REM3DI model or a standalone MACE
    featurizer prepared for pretraining. Its cutoff and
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

    @classmethod
    def from_export(
        cls,
        directory: Path,
        config: FeaturizerExport,
        *,
        device: torch.device,
        dtype: Literal["float32", "float64"],
    ) -> MaceConfig:
        """Use previously validated MACE metadata from a portable model."""
        result = cls(model_path=directory, device=str(device), dtype=dtype)
        result._export = config
        return result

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

    def get_per_layer_irreps(self) -> list[Irreps]:
        """The irreps each MACE message-passing layer (product stack) emits, in
        order. The full node features are their concatenation; per-layer access is
        for consumers that use a subset of the layers."""
        return [irreps_from_text(irreps) for irreps in self.export.per_layer_irreps]

    def read_source(self) -> FeaturizerState:
        """Load a pretraining source once and reuse its metadata during assembly."""
        source = read_featurizer_state(self.model_path)
        if self._export is not None and self._export != source.config:
            raise ValueError(
                f"The MACE configuration in {self.model_path} changed after validation"
            )
        self._export = source.config
        return source

    def build_featurizer(
        self, *, weights: dict[str, torch.Tensor] | None = None
    ) -> MaceFeaturizer:
        """The node-feature model (``remedi.model.featurizer``) on ``device``,
        eager (``compile_features`` compiles it)."""
        from remedi.model.featurizer.mace_featurizer import build_featurizer

        if weights is None:
            weights = self.read_source().weights
        return build_featurizer(
            self.export,
            weights,
            device=torch.device(self.device),
            dtype=self.torch_dtype,
            use_kernels=self.uses_kernels,
        )
