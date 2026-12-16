from typing import Annotated

import numpy as np
from e3nn.o3 import Irreps
from pydantic import (
    BeforeValidator,
    PlainSerializer,
    WithJsonSchema,
)

IrrepType = Annotated[
    Irreps,
    BeforeValidator(lambda v: Irreps(v)),
    PlainSerializer(lambda v: str(v), when_used="json"),
    WithJsonSchema(
        {
            "type": "string",
            "description": "A string representation of irreps.",
            "examples": [
                "10x0o + 5x1e + 3x2o",
            ],
        }
    ),
]

NumpyArrayType = Annotated[
    np.ndarray,
    BeforeValidator(lambda v: np.array(v)),
    PlainSerializer(lambda v: v.tolist()),
]
