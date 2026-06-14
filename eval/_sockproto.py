"""
eval/_sockproto.py
極簡 length-prefixed pickle socket 協定，供 ACT policy-server 橋接使用。

純標準函式庫 → **同時可在 isaaclab env (py3.11) 與 lerobot env (py3.12) import**。
這正是這個橋接存在的理由：lerobot 用 py3.12-only 語法，無法在 eval 的 py3.11 環境
直接 import，故 ACT 推論獨立跑在 lerobot env，eval 端透過此協定當 client 通訊。

訊息格式：8-byte big-endian 長度前綴 + pickle bytes（protocol 4，兩版 Python 通用）。
payload 內的 numpy array 以 buffer 序列化，跨 numpy 版本相容。
"""
from __future__ import annotations

import pickle
import socket
import struct
from typing import Any

import numpy as np

_PICKLE_PROTOCOL = 4  # py3.8+ 通用，避免 py3.12 預設 protocol 5 的相容疑慮


def _encode(obj: Any) -> Any:
    """把 numpy array 轉成中性 (bytes,dtype,shape) 表示，避免跨 numpy 版本 pickle 失敗。

    server(numpy 2.x) pickle 的 ndarray 會參照 `numpy._core`，client(numpy 1.x) 認不得；
    故 ndarray 一律降成純 bytes/str/tuple，兩端用 frombuffer 還原。
    """
    if isinstance(obj, np.ndarray):
        return {"__nd__": True, "b": obj.tobytes(), "dt": obj.dtype.str, "sh": tuple(obj.shape)}
    if isinstance(obj, dict):
        return {k: _encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_encode(v) for v in obj)
    return obj


def _decode(obj: Any) -> Any:
    if isinstance(obj, dict):
        if obj.get("__nd__"):
            return np.frombuffer(obj["b"], dtype=np.dtype(obj["dt"])).reshape(obj["sh"]).copy()
        return {k: _decode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_decode(v) for v in obj)
    return obj


def send_msg(sock: socket.socket, obj: Any) -> None:
    """送出一個 Python 物件（length-prefixed pickle；ndarray 中性編碼）。"""
    data = pickle.dumps(_encode(obj), protocol=_PICKLE_PROTOCOL)
    sock.sendall(struct.pack(">Q", len(data)) + data)


def recv_msg(sock: socket.socket) -> Any | None:
    """收一個物件；連線關閉時回傳 None。"""
    header = _recv_all(sock, 8)
    if header is None:
        return None
    (length,) = struct.unpack(">Q", header)
    payload = _recv_all(sock, length)
    if payload is None:
        return None
    return _decode(pickle.loads(payload))


def _recv_all(sock: socket.socket, n: int) -> bytes | None:
    """精確收滿 n bytes；對端關閉回傳 None。"""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)
