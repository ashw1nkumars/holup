"""Tensor element types from the GGUF specification (the ggml_type enum).

Block sizes follow ggml's type table (type_traits in ggml/src/ggml.c, block structs in
ggml-common.h). Types 40 to 42 and 39 are read from llama.cpp master at 2bbde6cd123c; the
retired types 31 to 33 and 36 come from c202cef16861 (2024-11-28), the last commit that still
defined them. Types 37 and 38 were only ever enum comments with no layout, so they stay
unknown. A missing block or byte size means "unknown", never "zero".
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class GGMLType:
    name: str
    block_size: int | None
    type_size: int | None


def _t(name: str, block: int | None, size: int | None) -> GGMLType:
    return GGMLType(name, block, size)


GGML_TYPES: dict[int, GGMLType] = {
    0: _t("F32", 1, 4),
    1: _t("F16", 1, 2),
    2: _t("Q4_0", 32, 18),
    3: _t("Q4_1", 32, 20),
    6: _t("Q5_0", 32, 22),
    7: _t("Q5_1", 32, 24),
    8: _t("Q8_0", 32, 34),
    9: _t("Q8_1", 32, 36),
    10: _t("Q2_K", 256, 84),
    11: _t("Q3_K", 256, 110),
    12: _t("Q4_K", 256, 144),
    13: _t("Q5_K", 256, 176),
    14: _t("Q6_K", 256, 210),
    15: _t("Q8_K", 256, 292),
    16: _t("IQ2_XXS", 256, 66),
    17: _t("IQ2_XS", 256, 74),
    18: _t("IQ3_XXS", 256, 98),
    19: _t("IQ1_S", 256, 50),
    20: _t("IQ4_NL", 32, 18),
    21: _t("IQ3_S", 256, 110),
    22: _t("IQ2_S", 256, 82),
    23: _t("IQ4_XS", 256, 136),
    24: _t("I8", 1, 1),
    25: _t("I16", 1, 2),
    26: _t("I32", 1, 4),
    27: _t("I64", 1, 8),
    28: _t("F64", 1, 8),
    29: _t("IQ1_M", 256, 56),
    30: _t("BF16", 1, 2),
    31: _t("Q4_0_4_4", 32, 18),
    32: _t("Q4_0_4_8", 32, 18),
    33: _t("Q4_0_8_8", 32, 18),
    34: _t("TQ1_0", 256, 54),
    35: _t("TQ2_0", 256, 66),
    36: _t("IQ4_NL_4_4", 32, 18),
    39: _t("MXFP4", 32, 17),
    40: _t("NVFP4", 64, 36),
    41: _t("Q1_0", 128, 18),
    42: _t("Q2_0", 64, 18),
    43: _t("F8_E4M3", 1, 1),
}


def tensor_nbytes(ggml_type: int, dims: tuple[int, ...]) -> int | None:
    """Byte size of a tensor, or None when the type or its size is unknown or the shape does
    not fit the type's block size."""
    info = GGML_TYPES.get(ggml_type)
    if info is None or info.block_size is None or info.type_size is None or not dims:
        return None
    if dims[0] % info.block_size:
        return None
    elements = 1
    for dim in dims:
        elements *= dim
    return elements // info.block_size * info.type_size


# llama.cpp's llama_ftype, the values of general.file_type. Gaps are removed or retired formats.
FILE_TYPES: dict[int, str] = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "MOSTLY_Q4_0",
    3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1",
    10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M",
    13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K",
    19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_Q2_K_S",
    22: "MOSTLY_IQ3_XS",
    23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S",
    25: "MOSTLY_IQ4_NL",
    26: "MOSTLY_IQ3_S",
    27: "MOSTLY_IQ3_M",
    28: "MOSTLY_IQ2_S",
    29: "MOSTLY_IQ2_M",
    30: "MOSTLY_IQ4_XS",
    31: "MOSTLY_IQ1_M",
    32: "MOSTLY_BF16",
    36: "MOSTLY_TQ1_0",
    37: "MOSTLY_TQ2_0",
    38: "MOSTLY_MXFP4_MOE",
}
