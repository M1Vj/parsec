"""Offline stream controls for the schema probe's hard byte cap."""

import io
import json
from unittest.mock import Mock

import numpy as np
import pytest

from parsec.data import fetch_first_rows


class RecordingResponse(io.BytesIO):
    def __init__(self, payload):
        super().__init__(payload)
        self.read_sizes = []
        self.bytes_read = 0

    def read(self, size=-1):
        self.read_sizes.append(size)
        chunk = super().read(size)
        self.bytes_read += len(chunk)
        return chunk


def stub_response(monkeypatch, payload):
    response = RecordingResponse(payload)
    opener = Mock(return_value=response)
    monkeypatch.setattr("urllib.request.urlopen", opener)
    return response, opener


class IndexCap:
    def __index__(self):
        return 127


@pytest.mark.parametrize("cap", [
    127, np.int8(127), np.uint8(255), np.int16(32767),
    np.uint16(65535), np.int32(127), np.uint32(127),
    np.int64(127), np.uint64(127), np.array(127, dtype=np.int8),
    np.array(255, dtype=np.uint8), np.array(127, dtype=np.uint64), IndexCap(),
])
def test_integer_caps_read_at_most_one_sentinel_byte(monkeypatch, cap):
    expected_cap = cap.__index__()
    payload = json.dumps({"rows": "x" * (expected_cap + 100)}).encode()
    response, opener = stub_response(monkeypatch, payload)

    with pytest.raises(ValueError, match="payload exceeded"):
        fetch_first_rows(max_bytes=cap)

    opener.assert_called_once()
    assert response.read_sizes == [expected_cap + 1]
    assert type(response.read_sizes[0]) is int
    assert response.bytes_read == expected_cap + 1
    assert response.closed


@pytest.mark.parametrize("cap", [-1, -2, -1000, np.int8(-128), np.int64(-1),
                                 np.array(-2, dtype=np.int16)])
def test_negative_caps_fail_before_opening_connection(monkeypatch, cap):
    response, opener = stub_response(monkeypatch, b'{"rows":[]}')
    with pytest.raises(ValueError, match="max_bytes must be nonnegative"):
        fetch_first_rows(max_bytes=cap)
    opener.assert_not_called()
    assert response.read_sizes == []


@pytest.mark.parametrize("cap", [1.0, 1.5, float("nan"), float("inf"), None,
                                 "127", np.float64(127), np.array([127]),
                                 np.array(127.0)])
def test_noninteger_caps_fail_before_opening_connection(monkeypatch, cap):
    response, opener = stub_response(monkeypatch, b'{"rows":[]}')
    with pytest.raises(TypeError):
        fetch_first_rows(max_bytes=cap)
    opener.assert_not_called()
    assert response.read_sizes == []


@pytest.mark.parametrize("extra_space", [0, 1, 20])
def test_json_payload_at_or_below_byte_cap_is_returned(monkeypatch, extra_space):
    payload = '{"text":"café 🌿","rows":[]}'.encode("utf-8")
    response, opener = stub_response(monkeypatch, payload)
    result = fetch_first_rows(max_bytes=len(payload) + extra_space)
    assert result == {"text": "café 🌿", "rows": []}
    assert response.read_sizes == [len(payload) + extra_space + 1]
    assert response.bytes_read == len(payload)
    assert response.closed
    assert opener.call_args.kwargs == {"timeout": 30}


@pytest.mark.parametrize("cap", [0, False, True])
def test_zero_and_boolean_caps_keep_bounded_read_semantics(monkeypatch, cap):
    response, _ = stub_response(monkeypatch, b"{}")
    with pytest.raises(ValueError, match="payload exceeded"):
        fetch_first_rows(max_bytes=cap)
    assert response.read_sizes == [int(cap) + 1]
    assert response.bytes_read == int(cap) + 1


def test_default_cap_and_request_are_preserved(monkeypatch):
    response, opener = stub_response(monkeypatch, b'{"rows":[]}')
    assert fetch_first_rows(dataset="owner/name", config="a b", split="train/extra") == {"rows": []}
    assert response.read_sizes == [1_000_001]
    request = opener.call_args.args[0]
    assert request.full_url == (
        "https://datasets-server.huggingface.co/first-rows?"
        "dataset=owner%2Fname&config=a%20b&split=train%2Fextra"
    )
    assert request.get_header("User-agent") == "parsec-schema-probe/1.0"


@pytest.mark.parametrize("payload,error", [(b"not-json", json.JSONDecodeError),
                                          (b"\xff", UnicodeDecodeError)])
def test_decoding_errors_do_not_leak_the_response(monkeypatch, payload, error):
    response, _ = stub_response(monkeypatch, payload)
    with pytest.raises(error):
        fetch_first_rows(max_bytes=20)
    assert response.closed
