"""Minimal QR Code encoder — standard library only.

The phone pairs by scanning one URL (``ws://<lan-ip>:<port>?token=…``), so the
desktop only ever needs byte mode at a small size. This implements versions
1–10 with all four error-correction levels (level M by default), including the
Reed-Solomon blocks, mask selection and format/version bits — enough for any
LAN URL, without adding a rendering or QR dependency to the project.

Usage::

    code = encode("ws://192.168.1.10:8765?token=abc")
    code.size        # modules per side (21 for version 1)
    code.matrix      # list[list[bool]], True is a dark module
    code.render()    # list[str] with '#' / ' ' rows, handy for logs/tests
"""

from __future__ import annotations

from dataclasses import dataclass

# version -> ecc -> (ec codewords per block, [(block count, data codewords), ...])
_TABLES: dict[int, dict[str, tuple[int, list[tuple[int, int]]]]] = {
    1: {"L": (7, [(1, 19)]), "M": (10, [(1, 16)]),
        "Q": (13, [(1, 13)]), "H": (17, [(1, 9)])},
    2: {"L": (10, [(1, 34)]), "M": (16, [(1, 28)]),
        "Q": (22, [(1, 22)]), "H": (28, [(1, 16)])},
    3: {"L": (15, [(1, 55)]), "M": (26, [(1, 44)]),
        "Q": (18, [(2, 17)]), "H": (22, [(2, 13)])},
    4: {"L": (20, [(1, 80)]), "M": (18, [(2, 32)]),
        "Q": (26, [(2, 24)]), "H": (16, [(4, 9)])},
    5: {"L": (26, [(1, 108)]), "M": (24, [(2, 43)]),
        "Q": (18, [(2, 15), (2, 16)]), "H": (22, [(2, 11), (2, 12)])},
    6: {"L": (18, [(2, 68)]), "M": (16, [(4, 27)]),
        "Q": (24, [(4, 19)]), "H": (28, [(4, 15)])},
    7: {"L": (20, [(2, 78)]), "M": (18, [(4, 31)]),
        "Q": (18, [(2, 14), (4, 15)]), "H": (26, [(4, 13), (1, 14)])},
    8: {"L": (24, [(2, 97)]), "M": (22, [(2, 38), (2, 39)]),
        "Q": (22, [(4, 18), (2, 19)]), "H": (26, [(4, 14), (2, 15)])},
    9: {"L": (30, [(2, 116)]), "M": (22, [(3, 36), (2, 37)]),
        "Q": (20, [(4, 16), (4, 17)]), "H": (24, [(4, 12), (4, 13)])},
    10: {"L": (18, [(2, 68), (2, 69)]), "M": (26, [(4, 43), (1, 44)]),
         "Q": (24, [(6, 19), (2, 20)]), "H": (28, [(6, 15), (2, 16)])},
}

_ALIGNMENT: dict[int, list[int]] = {
    1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34],
    7: [6, 22, 38], 8: [6, 24, 42], 9: [6, 26, 46], 10: [6, 28, 50],
}

_ECC_BITS = {"L": 0b01, "M": 0b00, "Q": 0b11, "H": 0b10}

# Mask predicates, indexed by mask id.
_MASKS = (
    lambda r, c: (r + c) % 2 == 0,
    lambda r, c: r % 2 == 0,
    lambda r, c: c % 3 == 0,
    lambda r, c: (r + c) % 3 == 0,
    lambda r, c: (r // 2 + c // 3) % 2 == 0,
    lambda r, c: (r * c) % 2 + (r * c) % 3 == 0,
    lambda r, c: ((r * c) % 2 + (r * c) % 3) % 2 == 0,
    lambda r, c: ((r + c) % 2 + (r * c) % 3) % 2 == 0,
)


# ------------------------------------------------------------ finite field


def _gf_tables() -> tuple[list[int], list[int]]:
    exp = [0] * 512
    log = [0] * 256
    value = 1
    for power in range(255):
        exp[power] = value
        log[value] = power
        value <<= 1
        if value & 0x100:
            value ^= 0x11D          # QR's primitive polynomial
    for power in range(255, 512):
        exp[power] = exp[power - 255]
    return exp, log


_EXP, _LOG = _gf_tables()


def _multiply(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def _generator(degree: int) -> list[int]:
    """Coefficients of (x - α⁰)(x - α¹)…(x - α^{degree-1})."""
    polynomial = [1]
    for power in range(degree):
        factor = _EXP[power]
        result = [0] * (len(polynomial) + 1)
        for index, coefficient in enumerate(polynomial):
            result[index] ^= coefficient
            result[index + 1] ^= _multiply(coefficient, factor)
        polynomial = result
    return polynomial


def _ec_codewords(data: bytes, count: int) -> bytes:
    """Reed-Solomon remainder of ``data`` for ``count`` EC codewords."""
    generator = _generator(count)
    remainder = bytearray(count)
    for byte in data:
        factor = byte ^ remainder[0]
        remainder = remainder[1:] + bytearray(1)
        for index, coefficient in enumerate(generator[1:]):
            remainder[index] ^= _multiply(coefficient, factor)
    return bytes(remainder)


# ------------------------------------------------------------------ encoding


def _append(bits: list[int], value: int, length: int) -> None:
    for shift in range(length - 1, -1, -1):
        bits.append((value >> shift) & 1)


def _data_codewords(payload: bytes, version: int, ecc: str) -> bytes:
    ec_count, blocks = _TABLES[version][ecc]
    capacity = sum(count * size for count, size in blocks)
    bits: list[int] = []
    _append(bits, 0b0100, 4)                       # byte mode
    _append(bits, len(payload), 8 if version < 10 else 16)
    for byte in payload:
        _append(bits, byte, 8)
    # Terminator, then pad to a whole byte.
    bits += [0] * min(4, capacity * 8 - len(bits))
    bits += [0] * (-len(bits) % 8)
    codewords = bytearray()
    for index in range(0, len(bits), 8):
        byte = 0
        for bit in bits[index:index + 8]:
            byte = (byte << 1) | bit
        codewords.append(byte)
    pads = (0xEC, 0x11)
    index = 0
    while len(codewords) < capacity:
        codewords.append(pads[index % 2])
        index += 1
    return bytes(codewords)


def _interleave(data: bytes, version: int, ecc: str) -> list[int]:
    """Split into blocks, append each block's EC, then interleave both."""
    ec_count, blocks = _TABLES[version][ecc]
    offset = 0
    data_blocks: list[bytes] = []
    ec_blocks: list[bytes] = []
    for count, size in blocks:
        for _ in range(count):
            block = data[offset:offset + size]
            offset += size
            data_blocks.append(block)
            ec_blocks.append(_ec_codewords(block, ec_count))
    out: list[int] = []
    for index in range(max(len(block) for block in data_blocks)):
        for block in data_blocks:
            if index < len(block):
                out.append(block[index])
    for index in range(ec_count):
        for block in ec_blocks:
            out.append(block[index])
    return out


# ------------------------------------------------------------------- matrix


def _blank(size: int) -> list[list[bool]]:
    return [[False] * size for _ in range(size)]


def _draw_finder(matrix: list[list[bool]], reserved: list[list[bool]],
                 row: int, col: int) -> None:
    size = len(matrix)
    for dr in range(-1, 8):
        for dc in range(-1, 8):
            r, c = row + dr, col + dc
            if not (0 <= r < size and 0 <= c < size):
                continue
            inside = 0 <= dr < 7 and 0 <= dc < 7
            dark = inside and (dr in (0, 6) or dc in (0, 6)
                               or (2 <= dr <= 4 and 2 <= dc <= 4))
            matrix[r][c] = dark
            reserved[r][c] = True


def _draw_alignment(matrix: list[list[bool]], reserved: list[list[bool]]) -> None:
    size = len(matrix)
    version = (size - 17) // 4
    centers = _ALIGNMENT.get(version, [])
    for row in centers:
        for col in centers:
            # Skip the three positions the finder patterns occupy.
            if (row == 6 and col == 6) or (row == 6 and col == size - 7) \
                    or (row == size - 7 and col == 6):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    matrix[row + dr][col + dc] = max(abs(dr), abs(dc)) != 1
                    reserved[row + dr][col + dc] = True


def _reserve_function_patterns(matrix: list[list[bool]],
                               reserved: list[list[bool]]) -> None:
    size = len(matrix)
    _draw_finder(matrix, reserved, 0, 0)
    _draw_finder(matrix, reserved, 0, size - 7)
    _draw_finder(matrix, reserved, size - 7, 0)
    # Timing patterns.
    for index in range(8, size - 8):
        dark = index % 2 == 0
        matrix[6][index] = dark
        matrix[index][6] = dark
        reserved[6][index] = True
        reserved[index][6] = True
    _draw_alignment(matrix, reserved)
    # Format-information areas (filled in after the mask is chosen) plus the
    # version information blocks for versions 7 and up.
    for index in range(9):
        reserved[8][index] = True
        reserved[index][8] = True
    for index in range(8):
        reserved[8][size - 1 - index] = True
        reserved[size - 1 - index][8] = True
    if size >= 45:                        # version >= 7
        for index in range(6):
            for offset in range(3):
                reserved[index][size - 11 + offset] = True
                reserved[size - 11 + offset][index] = True


def _place_data(matrix: list[list[bool]], reserved: list[list[bool]],
                bits: list[int]) -> None:
    size = len(matrix)
    index = 0
    right = size - 1
    while right >= 1:
        if right == 6:
            right = 5
        for vertical in range(size):
            for offset in range(2):
                col = right - offset
                upward = ((right + 1) & 2) == 0
                row = size - 1 - vertical if upward else vertical
                if reserved[row][col]:
                    continue
                if index < len(bits):
                    matrix[row][col] = bool(bits[index])
                    index += 1
                else:
                    matrix[row][col] = False
        right -= 2


def _format_bits(ecc: str, mask: int) -> int:
    data = (_ECC_BITS[ecc] << 3) | mask
    remainder = data
    for _ in range(10):
        remainder = (remainder << 1) ^ ((remainder >> 9) * 0x537)
    return ((data << 10) | remainder) ^ 0x5412


def _draw_format(matrix: list[list[bool]], ecc: str, mask: int) -> None:
    size = len(matrix)
    bits = _format_bits(ecc, mask)
    # First copy: below the top-left finder, then left of it.
    for index in range(6):
        matrix[index][8] = bool((bits >> index) & 1)
    matrix[7][8] = bool((bits >> 6) & 1)
    matrix[8][8] = bool((bits >> 7) & 1)
    matrix[8][7] = bool((bits >> 8) & 1)
    for index in range(9, 15):
        matrix[8][14 - index] = bool((bits >> index) & 1)
    # Second copy: right of the top-right finder, then above the bottom-left.
    for index in range(8):
        matrix[8][size - 1 - index] = bool((bits >> index) & 1)
    for index in range(8, 15):
        matrix[size - 15 + index][8] = bool((bits >> index) & 1)
    matrix[size - 8][8] = True            # the always-dark module


def _draw_version(matrix: list[list[bool]]) -> None:
    size = len(matrix)
    version = (size - 17) // 4
    if version < 7:
        return
    remainder = version
    for _ in range(12):
        remainder = (remainder << 1) ^ ((remainder >> 11) * 0x1F25)
    bits = (version << 12) | remainder
    for index in range(18):
        bit = bool((bits >> index) & 1)
        matrix[size - 11 + index % 3][index // 3] = bit
        matrix[index // 3][size - 11 + index % 3] = bit


def _penalty(matrix: list[list[bool]]) -> int:
    size = len(matrix)
    score = 0
    for rows in (matrix, [list(column) for column in zip(*matrix)]):
        for line in rows:
            run = 1
            for index in range(1, size):
                if line[index] == line[index - 1]:
                    run += 1
                else:
                    if run >= 5:
                        score += 3 + run - 5
                    run = 1
            if run >= 5:
                score += 3 + run - 5
            for index in range(size - 10):
                window = "".join("1" if bit else "0" for bit in line[index:index + 11])
                if window == "10111010000" or window == "00001011101":
                    score += 40
    for row in range(size - 1):
        for col in range(size - 1):
            block = (matrix[row][col], matrix[row][col + 1],
                     matrix[row + 1][col], matrix[row + 1][col + 1])
            if block[0] == block[1] == block[2] == block[3]:
                score += 3
    dark = sum(1 for row in matrix for bit in row if bit)
    percent = dark * 100 // (size * size)
    score += 10 * (abs(percent - 50) // 5)
    return score


def _apply_mask(matrix: list[list[bool]], reserved: list[list[bool]],
                mask: int) -> list[list[bool]]:
    size = len(matrix)
    predicate = _MASKS[mask]
    return [
        [matrix[row][col] ^ (predicate(row, col) and not reserved[row][col])
         for col in range(size)]
        for row in range(size)
    ]


def _version_for(payload: bytes, ecc: str) -> int:
    for version in range(1, 11):
        capacity = sum(count * size
                       for count, size in _TABLES[version][ecc][1]) * 8
        header = 4 + (8 if version < 10 else 16) + 8 * len(payload)
        if header + 4 <= capacity:
            return version
    raise ValueError(
        f"payload of {len(payload)} bytes is too large for a version-10 QR code")


@dataclass(frozen=True)
class QRCode:
    matrix: list[list[bool]]
    version: int
    mask: int
    ecc: str

    @property
    def size(self) -> int:
        return len(self.matrix)

    def render(self, border: int = 2, dark: str = "##", light: str = "  ") -> str:
        """ASCII art (used by logs and tests, never by the UI)."""
        padded = [light] * (self.size + 2 * border)
        lines = ["".join(padded) for _ in range(border)]
        for row in self.matrix:
            body = "".join(dark if bit else light for bit in row)
            lines.append("".join(padded[:border]) + body
                         + "".join(padded[border + self.size:]))
        lines += ["".join(padded) for _ in range(border)]
        return "\n".join(lines)


def encode(text: str, ecc: str = "M", version: int | None = None) -> QRCode:
    """Encode ``text`` as UTF-8 bytes into a QR matrix."""
    ecc = ecc.upper()
    if ecc not in _ECC_BITS:
        raise ValueError(f"unknown error-correction level {ecc!r}")
    payload = text.encode("utf-8")
    chosen = version or _version_for(payload, ecc)
    if chosen not in _TABLES:
        raise ValueError(f"unsupported QR version {chosen}")
    capacity = sum(count * size
                   for count, size in _TABLES[chosen][ecc][1]) * 8
    header = 4 + (8 if chosen < 10 else 16) + 8 * len(payload)
    if header > capacity:
        raise ValueError(
            f"payload of {len(payload)} bytes does not fit in version {chosen}-{ecc}")

    codewords = _interleave(_data_codewords(payload, chosen, ecc), chosen, ecc)
    bits: list[int] = []
    for codeword in codewords:
        _append(bits, codeword, 8)

    size = 17 + 4 * chosen
    base = _blank(size)
    reserved = _blank(size)
    _reserve_function_patterns(base, reserved)
    _place_data(base, reserved, bits)

    best: tuple[int, int, list[list[bool]]] | None = None
    for mask in range(8):
        candidate = _apply_mask(base, reserved, mask)
        _draw_format(candidate, ecc, mask)
        _draw_version(candidate)
        score = _penalty(candidate)
        if best is None or score < best[0]:
            best = (score, mask, candidate)
    assert best is not None
    return QRCode(matrix=best[2], version=chosen, mask=best[1], ecc=ecc)
