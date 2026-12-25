"""Logarithmic fidelity wire encoding and L3 header integration."""
import unittest
import numpy as np

from test_protocols import Packet
from qcns.python.components.packet.protocol import (
    encode_fidelity, decode_fidelity, L3_Protocol, L3_CRP, L3_FRP, L3_ERP,
    L3_PRP, L3_ECP, L7_Protocol,
)


class FidelityHeaderTests(unittest.TestCase):
    def test_public_base_constructor_fidelity_keyword(self) -> None:
        header = L3_Protocol(1, 2, 1, 2, 1, 1, 0, fidelity=.99)
        self.assertIsInstance(header.fidelity_ir, np.uint8)
        self.assertEqual(header.fidelity_ir, encode_fidelity(.99))

    def test_numpy_payload_wire_size_matches_native_values(self) -> None:
        numerical = {'fidelity_ir': np.uint8(5), 'count': np.int64(3),
                     'outcomes': np.array([True, False]), 'nested': [np.float64(.5)], 'bytes': b'AB'}
        native = {'fidelity_ir': 5, 'count': 3, 'outcomes': [True, False],
                  'nested': [.5], 'bytes': [65, 66]}
        for header_type in (L3_PRP, L3_ECP):
            first = header_type(1, 2, 'SYN', (1, 0), (1, 1), numerical)
            second = header_type(1, 2, 'SYN', (1, 0), (1, 1), native)
            self.assertEqual(len(first), len(second))
            self.assertIsInstance(first.data['fidelity_ir'], np.uint8)
            with self.assertRaises(TypeError):
                len(header_type(1, 2, 'SYN', (1, 0), (1, 1), {'unsupported': object()}))
        self.assertEqual(len(L7_Protocol(1, 0, numerical)), len(L7_Protocol(1, 0, native)))

    def test_all_bytes_round_trip(self):
        codes = np.arange(256, dtype=np.uint8)
        decoded = decode_fidelity(codes)
        np.testing.assert_array_equal(encode_fidelity(decoded), codes)
        self.assertEqual(decoded[0], 1.0)
        self.assertEqual(decoded[-1], 0.5)
        self.assertTrue(np.all(np.diff(decoded) < 0))

    def test_conservative_quantization_and_original_formula(self):
        values = np.linspace(.5, 1, 10001).reshape(73, 137)
        codes = encode_fidelity(values)
        self.assertEqual(codes.dtype, np.uint8)
        expected = np.ceil(31.875 * np.log2(511 - 510 * values)).astype(np.uint8)
        np.testing.assert_array_equal(codes, expected)
        self.assertTrue(np.all(decode_fidelity(codes) <= values))
        levels = decode_fidelity(np.arange(1, 255))
        np.testing.assert_array_equal(encode_fidelity(np.nextafter(levels, 0)), np.arange(2, 256))
        np.testing.assert_array_equal(encode_fidelity(np.nextafter(levels, 1)), np.arange(1, 255))

    def test_invalid_inputs_do_not_wrap(self):
        for value in (0, .49, 1.01, np.nan, np.inf, True, '0.9', 1j):
            with self.assertRaises(ValueError):
                encode_fidelity(value)
        for value in (-1, 256, .5, 1.0, np.nan, True, '1'):
            with self.assertRaises(ValueError):
                decode_fidelity(value)

    def test_headers_packet_copy_and_wire_length(self):
        for cls in (L3_CRP, L3_FRP, L3_ERP):
            header = cls(1, 3, 1, 2, 1, 1, fidelity=.99)
            self.assertEqual(header.fidelity, decode_fidelity(encode_fidelity(.99)))
            self.assertEqual(len(header), 1066)
            original = header.fidelity_ir
            with self.assertRaises(ValueError):
                header.fidelity = [1]
            self.assertEqual(header.fidelity_ir, original)
        packet = Packet(1, 2, l3_fidelity=.95)
        self.assertTrue(packet.has_l3)
        self.assertEqual(len(packet), 1066)
        copied = packet.copy()
        copied.set_hop(2, 3)
        self.assertEqual(copied.l3_fidelity_ir, packet.l3_fidelity_ir)
        copied.l3_fidelity_ir = 0
        self.assertEqual(copied.l3_fidelity, 1)
        self.assertLess(packet.l3_fidelity, 1)
        packet.l3_fidelity = .5
        self.assertEqual(packet.l3_fidelity_ir, 255)
        with self.assertRaises(ValueError):
            Packet(1, 2).l3_fidelity = .9
