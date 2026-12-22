import torch,statistics
from safetensors import safe_open
from vllm.model_executor.kernels.linear import init_mxfp4_linear_kernel,EmulationMxfp4LinearKernel,MxFp4LinearLayerConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic
torch.manual_seed(42)
def sample(g,n):
    g.replay()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(n):g.replay()
    b.record();b.synchronize()
    return a.elapsed_time(b)*1000/n
@torch.inference_mode()
def bench(name,parts,l,k):
 with safe_open('/model/model.safetensors',framework='pt') as f:
    w,s=[torch.cat([f.get_tensor(f'model.language_model.layers.{l}.{p}.{suffix}') for p in parts]).cuda() for suffix in ('weight','weight_scale')]
 def layer():
    m=torch.nn.Module()
    m.weight=torch.nn.Parameter(w.clone(),False)
    m.weight_scale=torch.nn.Parameter(s.clone(),False)
    return m
 for key in [kMxfp4Dynamic,None]:
    base=EmulationMxfp4LinearKernel(MxFp4LinearLayerConfig(key))
    test=init_mxfp4_linear_kernel(key)
    assert type(test).__name__=='AiterW4A16MxFp4LinearKernel'
    pair=[(op,layer()) for op in [base,test]]
    for op,module in pair:op.process_weights_after_loading(module)
    for m in [1,8,64,512,2048]:
        x=torch.randn((m,k),device='cuda',dtype=torch.bfloat16)*k**-.5
        graphs=[];outs=[]
        for op,module in pair:
            for _ in range(2): op.apply_weights(module,x)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): y=op.apply_weights(module,x)
            g.replay();graphs.append(g);outs.append(y)
        torch.testing.assert_close(*outs,atol=.03125,rtol=.016)
        times=[[],[]]
        for r in range(6):
            for i in [r%2,1-r%2]:times[i].append(sample(graphs[i],3 if m<512 else 1))
        a,b=map(statistics.median,times)
        print(name,'qdq' if key else 'bf16',m,round(a,2),round(b,2),round(a/b,3),flush=True)
for args in [('down',['mlp.down_proj'],32,17408),('gate-up',['mlp.gate_proj','mlp.up_proj'],32,5120),('QKV',['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj'],35,5120),('QKVZ',['linear_attn.in_proj_qkv','linear_attn.in_proj_z'],32,5120),('out',['self_attn.o_proj'],35,6144),('BA',['linear_attn.in_proj_b','linear_attn.in_proj_a'],32,5120)]:bench(*args)
