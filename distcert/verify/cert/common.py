"""Constants and the result type of the lower-bound certificate checker."""

from __future__ import annotations

from dataclasses import dataclass, field

MAGIC = b"FDLB"
VERSIONS = (1, 2, 3, 4, 5)
MAX_VARINT_BYTES = 5
VARINT_LIMIT = 1 << 32
MAX_SYMS = 256
MAX_LP_VALUE = 1 << 20
MAX_ENUM_DIM = 16
MAX_HEADER_BYTES = 1 << 26  # header_len above this is rejected (the header is read in full)
EXTRA_COUNT_FACTOR = 64  # extra checks per original row
EXTRA_TOTAL_FACTOR = 128  # original row references per original row
MAX_STAB_ROWS = 64  # CLOSE_STAB: rows of G summed
MAX_TAIL = 2  # CLOSE_TAIL: largest remaining budget b = W - w
MAX_DP_WIDTH = 28  # CLOSE_DP: largest number of active rows at a position, per query
MAX_DP_WORK = 1 << 34  # CLOSE_DP: sum over queries and positions of 2^width
MAX_DP_BUDGET = 250  # CLOSE_DP: largest b (table entries are 8-bit)
MAX_DP_ENTRIES = 1 << 22  # DP section: total row length of the DP rows, and of the logical rows
DP_ROWS_FACTOR = 4  # DP section: at most 4m DP rows
MAX_REGIONS = 64  # layout 4: regions a header may declare
MAX_REGION_ENTRIES = 1 << 20  # layout 4: total size of the declared regions
MAX_CLASS_ENTRIES = 1 << 22  # layout 5: total size of the logical class rows, and of the class terms
MAX_PROJ_ENTRIES = 1 << 22  # layout 5: total size of the projection groups, and of their sub-check rows
MAX_PROJ_TERMS = 1 << 16  # layout 5: projection terms a header may declare
MAX_PROJ_DIM = 20  # layout 5: largest dim ker H' of a projection term (the checker enumerates it)
MAX_CYCLE_LEN = 12  # layout 5: SPLIT_CYCLE l_max
MAX_CYCLE_CHILDREN = 1 << 22  # layout 5: children of one SPLIT_CYCLE
MAX_CYCLE_WORK = 1 << 32  # layout 5: steps of the cycle enumeration of one SPLIT_CYCLE

OP_LEVEL, OP_END, OP_ABORT = 0x01, 0x02, 0x03
OP_SPLIT_CHECK, OP_SPLIT_CHECK_ORD, OP_SPLIT_QUBIT, OP_SPLIT_SYM = 0x10, 0x11, 0x12, 0x13
OP_CLOSE_PACK, OP_CLOSE_LP, OP_CLOSE_LIN, OP_CLOSE_ENUM = 0x20, 0x21, 0x22, 0x23
OP_CLOSE_STAB, OP_CLOSE_SUBSET, OP_CLOSE_TAIL, OP_CLOSE_DP = 0x24, 0x25, 0x26, 0x27
OP_SPLIT_CLASS, OP_SPLIT_CYCLE, OP_CLOSE_PROJ, OP_CLOSE_CYCLE = 0x14, 0x15, 0x28, 0x29  # layout 5


@dataclass
class LevelResult:
    W: int
    outcome: str  # proved | failed | aborted | incomplete
    end_offset: int | None = None  # stream offset just past END / ABORT
    nodes: int = 0  # nodes entered, including automatically closed ones
    witness: list | None = None  # failed: support of a nontrivial logical of weight <= W
    found_offset: int | None = None  # failed: stream offset just past the record that reached the witness


@dataclass
class CheckReport:
    status: str  # ok | rejected
    reason: str = ""
    offset: int | None = None  # rejected: stream offset of the offending record
    n: int = 0
    even: bool = False  # every vector of ker H has even weight
    odd: bool = False  # every nontrivial logical has odd weight (k = 1; docs/certificates.md, section 1)
    levels: list = field(default_factory=list)

    def bound_of(self, W: int) -> int:
        """Lower bound on d given by a proved level W."""
        return W + 2 if (self.even and W % 2 == 0) or (self.odd and W % 2 == 1) else W + 1

    @property
    def lower_bound(self) -> int:
        if self.status != "ok":
            return 1
        return max([1] + [self.bound_of(lv.W) for lv in self.levels if lv.outcome == "proved"])
