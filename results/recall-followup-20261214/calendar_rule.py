"""Experiment only. Keep the original query and known-entity checks. Relax one month token only in names_fit."""
import calendar,contextvars,datetime,re
from functools import wraps
from contextlib import contextmanager
from agents_memory_ledger.engine.holographic import retrieval
from agents_memory_ledger.engine.semantic import judged_recall as rule, SemanticHolographicProvider
from agents_memory_ledger.core import Memory

MONTHS={name.lower():i for i,name in enumerate(calendar.month_name) if i}
WORD='(?:'+'|'.join(MONTHS)+')'
DAY=r'(?:0?[1-9]|[12][0-9]|3[01])(?:st|nd|rd|th)?'
DATE=re.compile(rf'\b(?:(?P<d1>{DAY})\s+(?P<m1>{WORD})|(?P<m2>{WORD})(?:\s+(?P<d2>{DAY}))?)(?:,\s*|\s+)(?P<y>(?:19|20)\d\d)\b',re.I)
MONTH=re.compile(rf'\b{WORD}\b',re.I)
ISO=re.compile(r'^(\d{4})-(\d\d)-(\d\d)(?:\s|$)')
NAMES=retrieval._inner_names
FIT=retrieval.FactRetriever.names_fit
DECIDE=rule.decide
READ=Memory.recall
EXPAND=SemanticHolographicProvider._two_hop_expand
request=contextvars.ContextVar('trial_request',default=None)
inside=contextvars.ContextVar('trial_candidate',default=False)
name_input=contextvars.ContextVar('trial_month',default=None)

def parse(query):
    hits=list(DATE.finditer(query))
    if len(hits)!=1:return None
    h=hits[0]
    mo=h['m1'] or h['m2']
    m=MONTHS[mo.lower()]
    y=int(h['y'])
    d=h['d1'] or h['d2']
    if d:
        day=int(re.match(r'\d+',d)[0])
        try:datetime.date(y,m,day)
        except ValueError:return None
        suffix={1:'st',2:'nd',3:'rd'}.get(day%10,'th') if day not in (11,12,13) else 'th'
        if not d.isdigit() and not d.lower().endswith(suffix):return None
    start,end=h.span('m1' if h['m1'] else 'm2')
    trimmed=query[:start]+mo.lower()+query[end:]
    if NAMES(trimmed)==NAMES(query):return None
    return (trimmed,y,m)
def matches(body,parsed):
    h=ISO.match(body)
    if not h:return False
    try:stamp=datetime.date.fromisoformat(body[:10])
    except ValueError:return False
    return (stamp.year,stamp.month)==parsed[1:]
def inner(q):
    context=name_input.get()
    return NAMES(context[1] if context and context[0]==q else q)
def fit(self,query,fact):
    if FIT(self,query,fact):return True
    req=request.get()
    if not req or not inside.get() or req['arm']=='base' or req['text']!=query or not req['date']:return False
    if req['arm']=='narrow' and not matches(fact['content'],req['date']):return False
    tk=name_input.set((query,req['date'][0]))
    try:return FIT(self,query,fact)
    finally:name_input.reset(tk)
def choose(facts,base,words,ask,tau,cap,addable):
    req=request.get()
    regular=DECIDE(facts,base,words,ask,tau,cap,addable)
    if not req:return regular
    orig,ptr=regular
    trace=req['trace']
    trace.update(orig=orig,ptr=ptr,first=orig,read=[(f['fact_id'],f['strict'],f.get('rank'),f.get('cos'),f['fact_id'] in words) for f in facts if 'strict' in f])
    if req['arm']=='base' or not req['date'] or not ask:return regular
    if req['arm']=='narrow' and (orig or not ptr):return regular
    def allowed(i):
        if req['arm']=='narrow' and i!=ptr[0]:return False
        token=inside.set(True)
        try:return addable(i)
        finally:inside.reset(token)
    after=DECIDE(facts,base,words,ask,tau,cap,allowed)
    trace['first']=after[0]
    if req['arm']=='narrow' and after[0]:
        assert after[0]==ptr[:1]
        trace['eligible']=True
    return after
@wraps(EXPAND)
def expand(self,*args,**kwargs):
    out=EXPAND(self,*args,**kwargs)
    req=request.get()
    if req:req['trace'].update(hop=True,extra=out)
    return out
@wraps(READ)
def read(self,prompt,*args,**kwargs):
    # Session prefixes route only this private benchmark. Source is checked separately.
    arm=kwargs['session_id'].split('-',1)[0]
    if arm not in ('wide','narrow') or kwargs['source']!='explicit':arm='base'
    trace=dict(arm=arm,hop=False,extra=[],orig=[],ptr=[],first=[],read=[])
    tk=request.set(dict(trace=trace,arm=arm,text=prompt,date=parse(prompt)))
    try:
        res=READ(self,prompt,*args,**kwargs)
        res['trial']=trace
        return res
    finally:request.reset(tk)
def install():
    assert (rule.ADD,rule.KEEP)==(.2,.2)
    assert rule.decide is DECIDE and Memory.recall is READ
    retrieval._inner_names=inner
    retrieval.FactRetriever.names_fit=fit
    rule.decide=choose
    Memory.recall=read
    SemanticHolographicProvider._two_hop_expand=expand
if __name__=='__main__':
    from agents_memory_ledger.__main__ import main
    install()
    raise SystemExit(main())
