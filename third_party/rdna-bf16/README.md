# RDNA BF16 worker extension

Use the extracted directory as the working directory. Keep the Python files
on disk so FlyDSL can read the kernel source. Use a compatible ROCm environment
with PyTorch, FlyDSL and vLLM installed. The development setup used PyTorch
2.13 or 2.14, FlyDSL 0.5.5 and vLLM with the worker initialization hook.

```bash
sha256sum -c SHA256SUMS
python -I -B verify_routes.py
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m integration.backend gfx1201
python -m integration.backend gfx1201 --operation shared_mlp --shape 4 512 2048 2048
```

The verification script checks the CPU-side launch geometry and cache reuse,
resolves the configurations and runs the dispatcher tests without GPU access.
In a separate process on an idle target GPU, run
`python -m integration.smoke --compile`. Add the argument
`--worker-extension-cls integration.RDNAWorker` to your vLLM command.
Keep the extracted directory on every worker's Python path.

Read [the public API and epilogue guards](integration/README.md#public-api-and-epilogue-guards)
before selecting an operation. The graph and eager tables are independent.
Read [the worker guide](integration/README.md) for call sites, graph warmup,
separate eager tables, optional Inkling patches and the LM-head benchmark.
The [shape list](sweep_shapes.csv) is per rank. No model files are included.
See [source notices](NOTICE.md).
