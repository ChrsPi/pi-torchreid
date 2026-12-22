"""Tests for utility functions."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickle
import sys
import zipfile

import numpy as np
import pytest
import torch
from torch import nn

from pi_torchreid.models import build_model
from pi_torchreid.utils import (
    check_isfile,
    collect_env_info,
    compute_model_complexity,
    count_num_param,
    load_checkpoint,
    mkdir_if_missing,
    re_ranking,
    resume_from_checkpoint,
    save_checkpoint,
    visualize_ranked_results,
)
from tests.fixtures.mock_datasets import create_mock_image_dataset


class _PickleOnlyPayload:
    """Simple custom object used to exercise pickle-based checkpoint loads."""

    def __init__(self, value):
        self.value = value


def _rewrite_pickle(source, target, old, new):
    """Copy a torch checkpoint, replacing bytes inside its pickle."""
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(target, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name.endswith("data.pkl"):
                assert old in data
                if old.isascii() and old.startswith(b"numpy"):  # GLOBAL opcodes are newline terminated
                    old, new = old + b"\n", new + b"\n"
                data = data.replace(old, new)
            dst.writestr(name, data)


class TestReRanking:
    """Test re_ranking function."""

    def test_re_ranking_basic(self):
        """Test basic re-ranking."""
        q_g_dist = np.random.rand(10, 100).astype(np.float32)
        q_q_dist = np.random.rand(10, 10).astype(np.float32)
        g_g_dist = np.random.rand(100, 100).astype(np.float32)

        reranked_dist = re_ranking(q_g_dist, q_q_dist, g_g_dist)
        assert reranked_dist.shape == q_g_dist.shape
        assert reranked_dist.dtype == np.float32

    def test_re_ranking_parameters(self):
        """Test re-ranking with different parameters."""
        q_g_dist = np.random.rand(5, 50).astype(np.float32)
        q_q_dist = np.random.rand(5, 5).astype(np.float32)
        g_g_dist = np.random.rand(50, 50).astype(np.float32)

        for k1, k2, lambda_val in [(10, 3, 0.2), (20, 6, 0.3), (30, 10, 0.5)]:
            reranked_dist = re_ranking(q_g_dist, q_q_dist, g_g_dist, k1=k1, k2=k2, lambda_value=lambda_val)
            assert reranked_dist.shape == q_g_dist.shape

    def test_re_ranking_small_matrices(self):
        """Test re-ranking with small matrices."""
        q_g_dist = np.random.rand(3, 10).astype(np.float32)
        q_q_dist = np.random.rand(3, 3).astype(np.float32)
        g_g_dist = np.random.rand(10, 10).astype(np.float32)

        reranked_dist = re_ranking(q_g_dist, q_q_dist, g_g_dist, k1=5, k2=2)
        assert reranked_dist.shape == q_g_dist.shape


class TestModelComplexity:
    """Test compute_model_complexity function."""

    def test_compute_model_complexity_basic(self):
        """Test basic model complexity computation."""
        model = build_model("resnet50", num_classes=10, loss="softmax", pretrained=False)
        num_params, flops = compute_model_complexity(model, (1, 3, 256, 128))
        assert num_params > 0
        assert flops > 0

    def test_compute_model_complexity_different_models(self):
        """Test with different models."""
        for model_name in ["resnet50_ibn_a", "osnet_x1_0", "pcb_p6"]:
            model = build_model(model_name, num_classes=10, loss="softmax", pretrained=False)
            num_params, flops = compute_model_complexity(model, (1, 3, 256, 128))
            assert num_params > 0
            assert flops > 0

    def test_compute_model_complexity_different_input_sizes(self):
        """Test with different input sizes."""
        model = build_model("resnet50", num_classes=10, loss="softmax", pretrained=False)
        for input_size in [(1, 3, 128, 64), (1, 3, 256, 128), (1, 3, 384, 192)]:
            num_params, flops = compute_model_complexity(model, input_size)
            assert num_params > 0
            assert flops > 0

    def test_compute_model_complexity_only_conv_linear(self):
        """Test with only_conv_linear parameter."""
        model = build_model("resnet50", num_classes=10, loss="softmax", pretrained=False)
        num_params1, flops1 = compute_model_complexity(model, (1, 3, 256, 128), only_conv_linear=True)
        num_params2, flops2 = compute_model_complexity(model, (1, 3, 256, 128), only_conv_linear=False)
        # Parameters should be the same
        assert num_params1 == num_params2
        # FLOPs might differ
        assert flops1 > 0
        assert flops2 > 0


class TestCheckpointUtilities:
    """Test checkpoint save/load utilities."""

    def test_save_load_checkpoint(self, tmp_path):
        """Test saving and loading checkpoints."""
        model = build_model("resnet50", num_classes=10, loss="softmax", pretrained=False)
        optimizer = torch.optim.Adam(model.parameters())

        state = {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": 1,
            "rank1": 0.5,
        }

        save_dir = tmp_path / "checkpoints"
        save_checkpoint(state, str(save_dir), is_best=False)

        # Check that file was created
        checkpoint_file = save_dir / "model.pth.tar-1"
        assert checkpoint_file.exists()

        # Load checkpoint
        loaded = load_checkpoint(str(checkpoint_file))
        assert "state_dict" in loaded
        assert "epoch" in loaded
        assert loaded["epoch"] == 1
        assert loaded["rank1"] == 0.5

    def test_save_checkpoint_is_best(self, tmp_path):
        """Test saving best checkpoint."""
        model = build_model("resnet50", num_classes=10, loss="softmax", pretrained=False)
        state = {
            "state_dict": model.state_dict(),
            "epoch": 1,
        }

        save_dir = tmp_path / "checkpoints"
        save_checkpoint(state, str(save_dir), is_best=True)

        # Check that best file was created
        best_file = save_dir / "model-best.pth.tar"
        assert best_file.exists()

    def test_load_checkpoint_nonexistent(self):
        """Test loading non-existent checkpoint."""
        with pytest.raises(FileNotFoundError):
            load_checkpoint("nonexistent_file.pth.tar")

    def test_load_checkpoint_safe_mode_rejects_pickled_objects(self, tmp_path):
        """Safe mode should reject checkpoint payloads that require pickle code execution."""
        checkpoint_file = tmp_path / "unsafe_payload.pth.tar"
        torch.save({"epoch": 1, "payload": _PickleOnlyPayload("unsafe")}, checkpoint_file)

        with pytest.raises(RuntimeError, match="safe=False"):
            load_checkpoint(str(checkpoint_file))

    def test_load_checkpoint_trusted_mode_allows_pickled_objects(self, tmp_path):
        """Trusted mode should load legacy pickle payloads."""
        checkpoint_file = tmp_path / "trusted_payload.pth.tar"
        torch.save({"epoch": 1, "payload": _PickleOnlyPayload("trusted")}, checkpoint_file)

        loaded = load_checkpoint(str(checkpoint_file), safe=False)
        assert isinstance(loaded["payload"], _PickleOnlyPayload)
        assert loaded["payload"].value == "trusted"

    @pytest.mark.parametrize("numpy_module", ["numpy._core.multiarray", "numpy.core.multiarray"])
    def test_safe_mode_loads_numpy_rank1(self, tmp_path, numpy_module):
        """Older checkpoints stored rank1 as numpy.float32, under the module path of NumPy 1 or 2."""
        written, checkpoint_file = tmp_path / "written.pth", tmp_path / "model.pth.tar-1"
        torch.save({"state_dict": {"w": torch.ones(2)}, "epoch": 1, "rank1": np.float32(0.75)}, written)
        _rewrite_pickle(written, checkpoint_file, b"numpy._core.multiarray", numpy_module.encode())

        allowed_before = list(torch.serialization.get_safe_globals())
        loaded = load_checkpoint(str(checkpoint_file))

        assert loaded["rank1"] == 0.75
        assert loaded["epoch"] == 1
        # The permission ends with the call.
        assert set(torch.serialization.get_safe_globals()) == set(allowed_before)
        with pytest.raises(pickle.UnpicklingError):
            torch.load(written, weights_only=True)

    def test_safe_mode_keeps_globals_the_caller_allowed(self, tmp_path):
        """Loading must not withdraw a permission that the application granted itself."""
        checkpoint_file = tmp_path / "model.pth.tar-1"
        torch.save({"epoch": 1, "rank1": np.float32(0.75)}, checkpoint_file)
        with torch.serialization.safe_globals([np.dtype]):
            load_checkpoint(str(checkpoint_file))
            assert np.dtype in torch.serialization.get_safe_globals()

    def test_safe_mode_loads_numpy_scalars_in_parallel_threads(self, tmp_path):
        """One load must not withdraw the permission that another one still needs."""
        checkpoint_file = tmp_path / "model.pth.tar-1"
        torch.save({"epoch": 1, "ranks": [np.float32(i) for i in range(300)]}, checkpoint_file)

        switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            with ThreadPoolExecutor(4) as pool:
                loaded = list(pool.map(load_checkpoint, [str(checkpoint_file)] * 100))
        finally:
            sys.setswitchinterval(switch_interval)
        assert all(checkpoint["ranks"][-1] == 299 for checkpoint in loaded)

    @pytest.mark.parametrize("wrap_saved", [False, True])
    @pytest.mark.parametrize("wrap_resumed", [False, True])
    def test_resume_ignores_data_parallel_wrapping(self, tmp_path, wrap_saved, wrap_resumed):
        """Earlier versions saved the "module." prefix of DataParallel models."""

        def build(wrap):
            model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
            return model, nn.DataParallel(model) if wrap else model

        saved, saved_wrapper = build(wrap_saved)
        save_checkpoint({"state_dict": saved_wrapper.state_dict(), "epoch": 3}, str(tmp_path))
        resumed, resumed_wrapper = build(wrap_resumed)

        assert resume_from_checkpoint(str(tmp_path / "model.pth.tar-3"), resumed_wrapper) == 3
        for name, value in saved.state_dict().items():
            assert torch.equal(resumed.state_dict()[name].cpu(), value.cpu())

    def test_resume_keeps_a_submodule_named_module(self, tmp_path):
        model, resumed = (nn.ModuleDict({"module": nn.Linear(2, 2)}) for _ in range(2))
        save_checkpoint({"state_dict": model.state_dict(), "epoch": 3}, str(tmp_path))
        resume_from_checkpoint(str(tmp_path / "model.pth.tar-3"), resumed)
        assert torch.equal(resumed["module"].weight, model["module"].weight)

    @pytest.mark.parametrize("value", [np.float64(0.5), np.zeros(2)], ids=["float64", "array"])
    def test_safe_mode_rejects_other_numpy_types(self, tmp_path, value):
        checkpoint_file = tmp_path / "model.pth.tar-1"
        torch.save({"epoch": 1, "payload": value}, checkpoint_file)
        with pytest.raises(RuntimeError, match="safe=False"):
            load_checkpoint(str(checkpoint_file))

    @pytest.mark.parametrize("safe", [True, False])
    def test_python2_byte_strings_load_without_patching_pickle(self, tmp_path, safe):
        """Checkpoints written by Python 2 can hold byte strings that are not valid UTF-8."""
        written, checkpoint_file = tmp_path / "written.pth", tmp_path / "py2.pth"
        torch.save({"state_dict": {"w": torch.ones(2)}, "name": "XXXX"}, written)
        # BINUNICODE "XXXX" -> SHORT_BINSTRING "caf\xe9"
        _rewrite_pickle(written, checkpoint_file, b"X\x04\x00\x00\x00XXXX", b"U\x04caf\xe9")

        originals = (pickle.load, pickle.Unpickler)
        loaded = load_checkpoint(str(checkpoint_file), safe=safe)

        assert loaded["name"] == "caf\xe9"
        assert torch.equal(loaded["state_dict"]["w"], torch.ones(2))
        assert (pickle.load, pickle.Unpickler) == originals


class TestCountNumParam:
    """Test count_num_param function."""

    def test_count_num_param_basic(self):
        """Test basic parameter counting."""
        model = build_model("resnet50", num_classes=10, loss="softmax", pretrained=False)
        with pytest.warns(UserWarning, match="deprecated"):
            num_params = count_num_param(model)
        assert num_params > 0
        assert isinstance(num_params, (int, float))

    def test_count_num_param_different_models(self):
        """Test with different models."""
        for model_name in ["resnet50_ibn_a", "osnet_x1_0", "pcb_p6"]:
            model = build_model(model_name, num_classes=10, loss="softmax", pretrained=False)
            with pytest.warns(UserWarning, match="deprecated"):
                num_params = count_num_param(model)
            assert num_params > 0


class TestTools:
    """Test basic tool functions."""

    def test_mkdir_if_missing(self, tmp_path):
        """Test mkdir_if_missing function."""
        new_dir = tmp_path / "new_directory"
        mkdir_if_missing(str(new_dir))
        assert new_dir.exists()
        assert new_dir.is_dir()

        # Should not raise error if directory already exists
        mkdir_if_missing(str(new_dir))

    def test_check_isfile(self, tmp_path):
        """Test check_isfile function."""
        # Test with existing file
        test_file = tmp_path / "test.txt"
        test_file.write_text("test")
        assert check_isfile(str(test_file)) is True

        # Test with non-existent file
        with pytest.warns(UserWarning, match="No file found"):
            assert check_isfile(str(tmp_path / "nonexistent.txt")) is False

        # Test with directory
        test_dir = tmp_path / "test_dir"
        test_dir.mkdir()
        with pytest.warns(UserWarning, match="No file found"):
            assert check_isfile(str(test_dir)) is False

    def test_collect_env_info_without_pip(self, monkeypatch):
        """PyTorch 2.6 raises AttributeError when pip is not installed, which must not stop a training run."""

        def fail():
            raise AttributeError("'NoneType' object has no attribute 'splitlines'")

        monkeypatch.setattr("torch.utils.collect_env.get_pretty_env_info", fail)
        assert torch.__version__ in collect_env_info()


class TestVisualizeRankedResults:
    """Test visualize_ranked_results function."""

    def test_writes_one_grid_per_query(self, tmp_path):
        """Each query yields one image holding the query and its top-k gallery matches."""
        _, query, gallery = create_mock_image_dataset(
            num_train=1, num_query=2, num_gallery=6, num_pids=2, num_cams=2, root_dir=tmp_path / "data"
        )
        distmat = np.random.rand(len(query), len(gallery))

        save_dir = tmp_path / "visrank"
        visualize_ranked_results(distmat, (query, gallery), width=32, height=64, save_dir=str(save_dir), topk=3)

        assert sorted(p.name for p in save_dir.iterdir()) == sorted(f"{Path(q[0]).stem}.jpg" for q in query)
