"""Scoped replacement for the AMD Inkling 2 target's LogitsProcessor."""

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from . import (
    _head_graphs,
    _capped_shapes,
    _direct_ops,
    _logits_shapes,
    logits_capped,
    logits_fp32,
)

# Subsets of the approved rank-local table with a separate two-GPU
# confirmation, keyed by (ISA, K). An empty tuple keeps the ordinary gather.
TP2_ROWS = {
    ("gfx1100", 2304): (32, 64, 128, 256, 512),
    ("gfx1100", 4608): (32, 64, 512),
    ("gfx1201", 2304): (6, 7, 8, 16, 32, 64, 128, 256, 512),
    ("gfx1201", 4608): (32, 128, 256, 512),
}
# Rank-local wins that did not survive the two-rank all-gather gate.
TP2_STOCK = {("gfx1201", 4608): (16, 64)}
_TP_GRID = (1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512)


def _key(x, w):
    return x.size(0), w.size(0), x.size(1), w.stride(0)


def _use_capped(x, w, local):
    """Keep collective routing separate from rank-local graph choices."""
    key = _key(x, w)
    graph = _head_graphs.get("capped")
    if local and graph is not None and key in graph.graph:
        # The registered dispatcher compiles on a warmup and uses the
        # ordinary eager choice until actual capture.
        return True
    if (
        not local
        and graph is not None
        and key in graph.graph
        and torch.cuda.is_current_stream_capturing()
    ):
        return False
    if key not in _capped_shapes:
        return False
    plain = _head_graphs.get("logits")
    if plain is not None and key in plain.graph:
        if torch.cuda.is_current_stream_capturing():
            return False
        if key not in plain.ready:
            # The eager fused path bypasses _apply_head. Warm the selected
            # separate FP32 path before its first graph capture.
            logits_fp32(x, w)
    return True


class RDNAInklingLogits(LogitsProcessor):
    """Keep the raw head available to all vLLM top-k and sampling helpers."""

    _tp_rows = frozenset()
    _tp_stock_rows = frozenset()

    def _local_policy(self, lm_head):
        weight = getattr(lm_head, "weight", None)
        if (
            "capped" not in _direct_ops
            or self.head_dtype != torch.float32
            or self.soft_cap != 30.0
            or self.scale != 1.0
            or self.logits_as_input
            or not self.use_all_gather
            or not isinstance(weight, torch.Tensor)
            or not weight.is_cuda
            or weight.ndim != 2
            or weight.dtype != torch.bfloat16
            or weight.size(0) != 100512
            or not isinstance(
                lm_head.quant_method,
                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
            )
        ):
            return 0, 0, 0
        arch = torch.cuda.get_device_properties(weight.device).gcnArchName.split(":")[0]
        k = weight.size(1)
        accepted = TP2_ROWS.get((arch, k), ())
        if not accepted:
            return 0, 0, 0
        mask = sum(
            1 << i
            for i, m in enumerate(_TP_GRID)
            if m in accepted and (m, 100512, k, k) in _capped_shapes
        )
        return int(arch[3:]), k, mask

    def configure_tp(self, lm_head, parallel_config):
        """Agree once at model construction, before any device graph is captured.

        Moving the pointwise cap across all-gather is safe only if both ranks
        do it. An absent kernel, unsupported device or mismatched policy must
        leave the pair on the original order. No extra per-step collective.
        """
        self._tp_rows = frozenset()
        self._tp_stock_rows = frozenset()
        if (
            lm_head.tp_size != 2
            or parallel_config.worker_extension_cls != "integration.RDNAWorker"
            or not torch.distributed.is_initialized()
        ):
            return
        from vllm.distributed import get_tp_group

        group = get_tp_group()
        if group.world_size != 2:
            return
        with torch.inference_mode(False):
            local = torch.tensor(
                self._local_policy(lm_head), dtype=torch.int64, device="cpu"
            )
            peers = [torch.empty_like(local), torch.empty_like(local)]
            torch.distributed.all_gather(peers, local, group=group.cpu_group)
        if torch.equal(peers[0], peers[1]):
            mask = int(local[2])
            self._tp_stock_rows = frozenset(
                TP2_STOCK.get(("gfx" + str(int(local[0])), int(local[1])), ())
            )
            self._tp_rows = frozenset(
                m for i, m in enumerate(_TP_GRID) if mask & (1 << i)
            )

    def _plain_fp32(self, lm_head, hidden_states, embedding_bias):
        return (
            self.head_dtype == torch.float32
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_cuda
            and embedding_bias is None
            and isinstance(
                lm_head.quant_method,
                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
            )
            and lm_head.weight.dtype == torch.bfloat16
        )

    def forward(self, lm_head, hidden_states, embedding_bias=None, skip_gather=False):
        if (
            not torch.compiler.is_compiling()
            and not self.logits_as_input
            and self.soft_cap == 30.0
            and self.scale == 1.0
            and hidden_states.ndim == 2
        ):
            # Route order is common to both ranks, independent of a local
            # pointer alignment, kernel registration or per-rank bias.
            gather = (
                not skip_gather
                and lm_head.tp_size == 2
                and hidden_states.size(0) in self._tp_rows
            )
            if (
                (gather or skip_gather or lm_head.tp_size == 1)
                and (_capped_shapes or "capped" in _head_graphs)
                and self._plain_fp32(lm_head, hidden_states, embedding_bias)
                and _use_capped(
                    hidden_states, lm_head.weight, skip_gather or lm_head.tp_size == 1
                )
            ):
                logits = logits_capped(hidden_states, lm_head.weight)
            elif gather:
                logits = self._apply_head(lm_head, hidden_states, embedding_bias)
                logits.div_(30.0).tanh_().mul_(30.0)
            else:
                return super().forward(
                    lm_head, hidden_states, embedding_bias, skip_gather
                )
            if skip_gather:
                return logits
            if gather:
                logits = self._gather_logits(logits)
            return None if logits is None else logits[..., : self.org_vocab_size]
        return super().forward(lm_head, hidden_states, embedding_bias, skip_gather)

    def _get_logits(self, hidden_states, lm_head, embedding_bias, skip_gather=False):
        if (
            not skip_gather
            and self._tp_stock_rows
            and lm_head.tp_size == 2
            and hidden_states.ndim == 2
            and hidden_states.size(0) in self._tp_stock_rows
        ):
            # Leave skip-gather and the separate raw top-k paths unchanged.
            logits = super()._apply_head(lm_head, hidden_states, embedding_bias)
            full = self._gather_logits(logits)
            return None if full is None else full[..., : self.org_vocab_size]
        return super()._get_logits(hidden_states, lm_head, embedding_bias, skip_gather)

    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        if "logits" in _direct_ops and self._plain_fp32(
            lm_head, hidden_states, embedding_bias
        ):
            flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            if (
                torch.compiler.is_compiling()
                or not _logits_shapes
                or _key(flat, lm_head.weight) in _logits_shapes
            ):
                out = logits_fp32(flat, lm_head.weight)
                return out.reshape(*hidden_states.shape[:-1], -1)
        return super()._apply_head(lm_head, hidden_states, embedding_bias)
