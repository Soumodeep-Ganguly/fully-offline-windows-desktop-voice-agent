"""Tests for the built-in QR encoder used for phone pairing.

The matrix below was cross-checked against a reference QR implementation
(qrcode + OpenCV decoding) when the encoder was written, so it doubles as a
regression guard on the framing, EC and mask code.
"""

import pytest

from net.qr import encode, _format_bits

PAIRING_URL = "ws://192.168.1.10:8765?token=" + "a" * 24

# encode("hello", ecc="L") — version 1, chosen mask 7.
GOLDEN_HELLO = [
    "111111100101101111111",
    "100000101101001000001",
    "101110101100101011101",
    "101110100101001011101",
    "101110101000101011101",
    "100000101001101000001",
    "111111101010101111111",
    "000000001111100000000",
    "110100110110001110110",
    "011111011100001000011",
    "001101111010110001101",
    "000101001001000001011",
    "000010110110101010000",
    "000000001111000110101",
    "111111101110010101110",
    "100000100111110110000",
    "101110100101001110001",
    "101110101011000101111",
    "101110100110100010101",
    "100000101110011000000",
    "111111101011100101010",
]


def as_rows(code) -> list[str]:
    return ["".join("1" if bit else "0" for bit in row) for row in code.matrix]


def test_short_payload_is_a_version_1_code():
    code = encode("hello")
    assert code.version == 1
    assert code.size == 21
    assert len(code.matrix) == code.size
    assert all(len(row) == code.size for row in code.matrix)
    assert 0 <= code.mask <= 7


def test_known_matrix_matches_reference():
    assert as_rows(encode("hello", ecc="L")) == GOLDEN_HELLO


def test_format_information_uses_standard_bits():
    # Well-known format strings for mask 0.
    assert _format_bits("L", 0) == 0x77C4
    assert _format_bits("M", 0) == 0x5412
    assert _format_bits("L", 0) != _format_bits("H", 0)


def test_finder_timing_and_separator_patterns():
    code = encode(PAIRING_URL)
    m = code.matrix
    size = code.size
    for row, col in ((0, 0), (0, size - 7), (size - 7, 0)):
        for dr in range(7):
            for dc in range(7):
                edge = dr in (0, 6) or dc in (0, 6)
                center = 2 <= dr <= 4 and 2 <= dc <= 4
                assert m[row + dr][col + dc] is (edge or center)
    # Timing patterns alternate on row/column 6.
    for index in range(8, size - 8):
        assert m[6][index] is (index % 2 == 0)
        assert m[index][6] is (index % 2 == 0)
    # The module next to the finders is always light (separator).
    assert m[7][7] is False
    assert m[7][size - 8] is False
    assert m[size - 8][7] is False
    # The dark module sits just above the bottom-left format strip.
    assert m[size - 8][8] is True


def test_format_bits_are_readable_back_from_the_matrix():
    from net.qr import (_apply_mask, _blank, _data_codewords, _draw_format,
                        _interleave, _place_data, _reserve_function_patterns)

    for ecc in ("L", "M", "Q", "H"):
        for mask in range(8):
            payload = b"hello"
            codewords = _interleave(_data_codewords(payload, 1, ecc), 1, ecc)
            bits: list[int] = []
            for codeword in codewords:
                for shift in range(7, -1, -1):
                    bits.append((codeword >> shift) & 1)
            base = _blank(21)
            reserved = _blank(21)
            _reserve_function_patterns(base, reserved)
            _place_data(base, reserved, bits)
            matrix = _apply_mask(base, reserved, mask)
            _draw_format(matrix, ecc, mask)

            expected = _format_bits(ecc, mask)
            # Read both copies back: column 8 top, and row 8 right.
            first = [matrix[i][8] for i in range(6)] + [matrix[7][8], matrix[8][8],
                                                        matrix[8][7]] + \
                    [matrix[8][14 - i] for i in range(9, 15)]
            second = [matrix[8][21 - 1 - i] for i in range(8)] + \
                     [matrix[21 - 15 + i][8] for i in range(8, 15)]
            for read in (first, second):
                value = sum(int(bit) << index for index, bit in enumerate(read))
                assert value == expected


def test_version_information_is_encoded_for_large_codes():
    from net.qr import _draw_version

    code = encode("a" * 120, ecc="M")
    assert code.version >= 7
    matrix = [row[:] for row in code.matrix]
    _draw_version(matrix)
    size = code.size
    bits = 0
    for index in range(18):
        bit = matrix[size - 11 + index % 3][index // 3]
        bits |= int(bit) << index
    assert (bits >> 12) == code.version


def test_pairing_url_stays_small():
    code = encode(PAIRING_URL)
    assert code.version <= 5
    assert code.size <= 37


def test_ascii_render_has_quiet_zone():
    lines = encode("hello").render(border=2).splitlines()
    assert len(lines) == 21 + 4
    assert set(lines[0]) == {" "}
    assert lines[0] == " " * (21 + 4) * 2
    assert all(len(line) == len(lines[0]) for line in lines)


def test_alignment_pattern_present_from_version_2():
    code = encode("a" * 40, ecc="L")
    assert code.version >= 2
    # Alignment pattern centres start at (18, 18) for version 2.
    center = 18
    assert code.matrix[center][center] is True
    assert code.matrix[center][center + 1] is False


def test_unknown_ecc_level_is_rejected():
    with pytest.raises(ValueError):
        encode("hello", ecc="Z")


def test_payload_too_large_is_rejected_clearly():
    with pytest.raises(ValueError, match="too large"):
        encode("a" * 1000)


def test_encoding_is_deterministic():
    assert as_rows(encode(PAIRING_URL)) == as_rows(encode(PAIRING_URL))


def test_empty_payload_is_valid():
    code = encode("")
    assert code.version == 1
    assert code.size == 21
