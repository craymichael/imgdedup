import sys
import types

import numpy as np
import pytest
import torch


def install_fake_transformers(monkeypatch):
    class Output:
        def __init__(self, lhs):
            self.last_hidden_state = lhs

    class FakeHFModel(torch.nn.Module):
        def forward(self, pixel_values):
            pooled = pixel_values.float().mean(dim=(2, 3))  # (n, 3)
            return Output(pooled.unsqueeze(1))  # (n, 1, 3); CLS = pooled

    mod = types.ModuleType("transformers")
    mod.AutoModel = types.SimpleNamespace(
        from_pretrained=lambda name: FakeHFModel()
    )
    monkeypatch.setitem(sys.modules, "transformers", mod)


def _arrs():
    rng = np.random.default_rng(0)
    return [
        rng.normal(size=(3, 224, 224)).astype(np.float32),
        rng.normal(size=(3, 224, 224)).astype(np.float32),
    ]


def test_embedder_cpu(monkeypatch, capsys):
    install_fake_transformers(monkeypatch)
    from imgdedup.embed import Embedder

    em = Embedder(model_name="fake/model", device="cpu")
    assert "Loading embedding model fake/model" in capsys.readouterr().out
    vecs = em.embed(_arrs())
    assert vecs.shape == (2, 3) and vecs.dtype == np.float16
    norms = np.linalg.norm(vecs.astype(np.float32), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-2)
    # Deterministic for identical input
    again = em.embed(_arrs())
    assert np.array_equal(vecs, again)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_embedder_cuda_fp16_path(monkeypatch):
    install_fake_transformers(monkeypatch)
    from imgdedup.embed import Embedder

    em = Embedder(model_name="fake/model", device="cuda")
    assert em.fp16
    vecs = em.embed(_arrs())
    assert vecs.shape == (2, 3) and vecs.dtype == np.float16
