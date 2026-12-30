import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops  # noqa: E402
from comfy.ldm.krea2.model import SingleStreamBlock  # noqa: E402


def test_block_runs_in_model_dtype_with_fp32_residual():
    torch.manual_seed(0)
    block = SingleStreamBlock(32, 2, 2, kvheads=1, dtype=torch.float16, operations=comfy.ops.manual_cast)
    block.load_state_dict({name: torch.randn_like(value) * 0.1 for name, value in block.state_dict().items()})
    dtypes = []
    for layer in (block.attn.wq, block.mlp.down):
        layer.register_forward_pre_hook(lambda module, args: dtypes.append(args[0].dtype))

    residual = torch.randn(1, 6, 32) * 1e6  # beyond the FP16 range
    vec = torch.randn(1, 1, 6 * 32, dtype=torch.float16)
    mask = torch.zeros(1, 1, 6, 6)
    mask[..., :2] = 1.4
    output = block(residual, vec, None, mask)

    assert dtypes == [torch.float16, torch.float16]
    assert output.dtype == torch.float32 and output.isfinite().all()
