"""Verify vLLM AOT keys for changing combinations of optional model hooks."""

from pathlib import Path
import tempfile

import vllm
from vllm.config import VllmConfig
from vllm.compilation.caching import compute_env_and_config_hashes

from . import _CALL_SITES, RDNAWorker, _compile_scope


def check():
    worker = RDNAWorker()
    worker.vllm_config = VllmConfig(additional_config={"keep": True})

    def state():
        return compute_env_and_config_hashes(worker.vllm_config)[1]

    baseline = state()
    keys = {baseline}
    for names in (
        ("vllm",),
        ("vllm", "hc_up_mix"),
        ("vllm", "gdn_pair"),
        ("vllm", "qsa_pair"),
        ("vllm", "gdn_pair", "qsa_pair", "hc_up_mix"),
    ):
        worker._rdna_libs = dict.fromkeys(names)
        _compile_scope(worker, "gfx1151", vllm.__file__)
        h = state()
        assert h not in keys, names
        keys.add(h)
        worker.destroy_worker_extension()
        assert state() == baseline
    with tempfile.TemporaryDirectory() as tmp:
        # Same operator set, different contents at one calling site.
        path = Path(tmp) / _CALL_SITES[1]
        path.parent.mkdir(parents=True)
        for content in ("before hook", "after hook"):
            path.write_text(content)
            worker._rdna_libs = dict.fromkeys(("vllm", "hc_up_mix"))
            _compile_scope(worker, "gfx1151", Path(tmp) / "__init__.py")
            h = state()
            assert h not in keys
            keys.add(h)
            worker.destroy_worker_extension()
            assert state() == baseline
    assert worker.vllm_config.additional_config == {"keep": True}
    print(len(keys), "distinct configuration hashes, original restored")


if __name__ == "__main__":
    check()
