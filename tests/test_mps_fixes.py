import torch

from sloppyomi import mps_fixes


def test_chunked_qk_matches_plain(monkeypatch):
    monkeypatch.setattr(mps_fixes, "CHUNK", 7)
    q = torch.randn(2, 3, 5, 50)
    k = torch.randn(2, 3, 5, 50)
    torch.testing.assert_close(mps_fixes._chunked_qk(q, k), q @ k.transpose(-2, -1))
