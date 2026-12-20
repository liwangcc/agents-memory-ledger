"""Run the exact frozen narrow rule, suppressing hop two only for a promoted pointer."""
import calendar_rule as c
from agents_memory_ledger.__main__ import main

def expand(self,*args,**kwargs):
    req=c.request.get()
    if req and req['trace'].get('eligible'):
        assert req['arm']=='narrow' and not req['trace']['orig'] and req['trace']['first']==req['trace']['ptr'][:1]
        req['trace']['skip_extra']=True
        return []
    return c.expand(self,*args,**kwargs)

if __name__=='__main__':
    c.install()
    c.SemanticHolographicProvider._two_hop_expand=expand
    raise SystemExit(main())
