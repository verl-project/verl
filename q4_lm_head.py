import torch
from q4_token_mask import restrict
import torch.nn.functional as F


class Score(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, labels, calculate_entropy=True):
        from vllm_ascend.worker.v2.sample.logprob import compute_token_logprobs

        assert w.dtype == x.dtype == torch.bfloat16
        h = x.reshape(-1, x.size(-1))
        ids = labels.reshape(-1, 1).long()
        assert len(h) == len(ids)
        ctx.save_for_backward(x, w, ids)
        ctx.set_materialize_grads(False)
        vals = []
        entropy = []
        with torch.autocast("npu", enabled=False):
            for a, b in zip(h.split(256), ids.split(256), strict=True):
                logits = restrict(F.linear(a, w))
                valid = (b >= 0) & (b < w.size(0))
                lp = compute_token_logprobs(logits, b.masked_fill(~valid, 0)).masked_fill(~valid, 0)
                vals.append(lp.flatten())
                if calculate_entropy:
                    lf = logits.float()
                    p = lf.softmax(-1)
                    entropy.append(
                        torch.logsumexp(lf, -1) - (p * lf.masked_fill(lf.isneginf(), 0)).sum(-1)
                    )
        ent = torch.cat(entropy).view_as(labels) if calculate_entropy else None
        return torch.cat(vals).view_as(labels), ent

    @staticmethod
    def backward(ctx, dlog, dent):
        x, w, ids = ctx.saved_tensors
        h = x.reshape(-1, x.size(-1))
        dx = torch.empty_like(h)
        dw = torch.zeros_like(w, dtype=torch.float32)
        with torch.autocast("npu", enabled=False):
            for i in range(0, len(h), 128):
                sl = slice(i, i + 128)
                z = restrict(F.linear(h[sl], w)).float()
                p = z.softmax(-1)
                z = z.masked_fill(z.isneginf(), 0)
                b = ids[sl]
                dz = torch.zeros_like(p)
                if dlog is not None:
                    valid = (b >= 0) & (b < w.size(0))
                    s = dlog.reshape(-1, 1)[sl].float().masked_fill(~valid, 0)
                    dz.scatter_(1, b.masked_fill(~valid, 0), s)
                    dz.sub_(s * p)
                if dent is not None:
                    dz.add_(
                        dent.reshape(-1, 1)[sl].float() * p * ((p * z).sum(-1, keepdim=True) - z)
                    )
                from q4_token_mask import EXCLUDED

                for token_id in EXCLUDED:
                    dz[:, token_id] = 0
                l = dz.bfloat16()
                dx[sl] = l @ w
                dw.add_(torch.mm(l.t(), h[sl], out_dtype=torch.float32))
        gradients = (dx.view_as(x), dw.to(w.dtype), None, None)
        return gradients[: len(ctx.needs_input_grad)]
