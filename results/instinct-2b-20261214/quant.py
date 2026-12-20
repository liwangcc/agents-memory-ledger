"""Weight-only integer inference for dense decoder projections. All other weights remain BF16."""
import torch
from torch import nn
from torch.nn import functional as F

GROUP=128

class Packed(nn.Module):
    def __init__(self,layer,bits,backend="native"):
        super().__init__()
        w=layer.weight.detach().float()
        self.in_features=layer.in_features
        self.out_features=layer.out_features
        self.bits=bits
        self.backend=backend
        assert layer.bias is None and w.shape[0]%8==0 and w.shape[1]%GROUP==0
        dtype=torch.bfloat16
        if bits==4:
            # Groupwise asymmetric, 128 contiguous input channels per group.
            z=w.view(w.size(0),-1,GROUP)
            lo,hi=z.amin(-1),z.amax(-1)
            s=((hi-lo)/15).clamp_min(1e-8)
            q=((z-lo.unsqueeze(-1))/s.unsqueeze(-1)).round().clamp(0,15).to(torch.uint8).reshape_as(w)
            sz=torch.stack([s,lo+8*s],dim=-1).transpose(0,1).contiguous().to(dtype)
            u=(q[:,::2]<<4)|q[:,1::2]
            data=torch.ops.aten._convert_weight_to_int4pack(u.contiguous(),8)
        else:
            assert bits==8
            s=(w.abs().amax(-1)/127).clamp_min(1e-8)
            data=(w/s[:,None]).round().clamp(-127,127).to(torch.int8)
            sz=s.to(dtype)
        self.register_buffer('packed',data)
        self.register_buffer('scales',sz)
    def forward(self,x):
        x2=x.reshape(-1,self.in_features).contiguous()
        if self.bits==4:
            y=torch.ops.aten._weight_int4pack_mm(x2,self.packed,GROUP,self.scales)
        elif self.backend=="native":
            y=torch.ops.aten._weight_int8pack_mm(x2,self.packed,self.scales)
        else:
            y=F.linear(x2,self.packed.to(x.dtype)*self.scales[:,None])
        return y.to(x.dtype).reshape(*x.shape[:-1],self.out_features)


@torch.no_grad()
def check(bits,backend='native'):
    torch.manual_seed(0)
    m=nn.Linear(2048,512,bias=False,dtype=torch.bfloat16,device='cuda')
    p=Packed(m,bits,backend)
    w=m.weight.float()
    if bits==4:
        z=w.view(-1,GROUP)
        lo,hi=z.amin(-1,keepdim=True),z.amax(-1,keepdim=True)
        s=((hi-lo)/15).clamp_min(1e-8)
        q=((z-lo)/s).round().clamp(0,15)
        ref=((q-8)*s.bfloat16().float()+(lo+8*s).bfloat16().float()).view_as(w)
    else:
        ref=p.packed.float()*p.scales.float()[:,None]
    errors=[]
    for length in (1,37,128,513):
        x=torch.randn((length,w.size(1)),device='cuda',dtype=torch.bfloat16)
        y=p(x).float()
        want=F.linear(x.float(),ref)
        errors.append(float((y-want).norm()/want.norm()))
    print('pack check',bits,backend,errors,flush=True)
    assert max(errors)<.015
    return errors


if __name__=='__main__':
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    for bits in [4,8]:
        try: check(bits)
        except Exception as e:
            print(type(e).__name__,str(e)[:400])
            if bits==8:check(bits,'unpack')
