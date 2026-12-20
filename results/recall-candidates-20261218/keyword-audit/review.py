"""Review the paired and public retrieval receipts without GPU inference. No tuning."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import unicodedata
from paired import HERE, LOCK_DIGEST, ev, scoring, source
from public import PROFILE, packs
from report_20261218 import paired


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def inputs(rows, shown=None):
    documents = [d for r in rows for d in r["docs"]]
    def terms(doc):
        return [x for x in doc["doc"].partition("\nKeywords: ")[2].split(", ") if x]
    summary = dict(questions=len(rows), documents=len(documents),
                   documents_with_keywords=sum(bool(terms(d)) for d in documents),
                   questions_without_docs=sum(not r["docs"] for r in rows),
                   words=sum(d["words"] for d in documents), nearest=sum(d["rank"]==0 for d in documents),
                   base=sum(bool(r["base"]) for r in rows), cosine=sum(d["cos"] is not None for d in documents))
    if shown is not None:
        counts = Counter()
        for r in rows:
            gold = set(r["targets"])
            if not gold:
                continue
            docs = [d for d in r["docs"] if d["key"] in gold]
            if len(docs)!=len(gold):
                group="missing_target"
            elif any(norm(t) in norm(r["q"]) for d in docs for t in terms(d)):
                group="verbatim"
            else:
                group="no_verbatim"
            counts[group]+=1
            counts[group+"_hit"]+=bool(set(shown[r["key"]][:5]) & gold)
        summary["target_keyword_in_question"]=dict(counts)
    return summary


def stats(rows, output, suite):
    assert set(output)=={r["key"] for r in rows}
    shown={k:x["shown"] for k,x in output.items()}
    assert all(len(facts)<=5 and len(set(facts))==len(facts) for facts in shown.values())
    m=ev.evidence(rows,shown,suite)
    counts=Counter()
    unit=lambda x:x.split("P",1)[0] if suite=="lme" else x
    for r in rows:
        result=output[r["key"]]
        refs=set(r["targets"])
        counts["judge_"+result["stages"]["judge"]]+=1
        if not refs and suite=="locomo":
            continue
        counts["tail"]+=len(result["tail"])
        counts["pointers"]+=len(result["pointers"])
        counts["off_target_pointers"]+=sum(unit(i) not in refs for i in result["pointers"])
        if not refs:
            continue
        def units(name):
            return {unit(i) for i in result.get(name,[])}
        seen=units("shown")
        counts["pointer_only"]+=bool(units("pointers")&refs) and not bool(seen&refs)
        if suite not in ("locomo","lme","pmb"):
            continue
        proxy={unit(d["key"]) for d in r["docs"]}
        first=units("first")
        both=first|units("second")
        assert seen<=both
        if not refs & seen:
            if refs & units("tail"):
                reason="later_body"
            elif refs & units("pointers"):
                reason="pointer"
            elif refs & both:
                reason="scored_unshown"
            else:
                reason="never_scored"
            counts["miss_"+reason]+=1
        counts["first_reachable"]+=bool(first&refs)
        counts["either_reachable"]+=bool(both&refs)
        counts["shown_recovered_from_proxy_misses"]+=bool(seen&refs) and not bool(proxy&refs)
        counts["only_via_expansion"]+=bool(refs&seen) and not bool(refs & {unit(i) for i in result["shown"]
                                              if i not in result.get("added",[])})
        counts["second_ran"]+="second" in result
        counts["proxy_reachable"]+=bool(proxy&refs)
        counts["outside_original_pool"]+=len((refs & seen)-proxy)
    if suite in ("locomo","lme","pmb"):
        assert sum(v for k,v in counts.items() if k.startswith("miss_"))==m["answerable"]-m["hit"]
    return dict(metrics=m, diagnostics=dict(counts))


def review(temp):
    assert ev.file_sha(scoring.LOCK)==LOCK_DIGEST
    spec=scoring.verify_freeze()
    assert ev.file_sha(Path(ev.policy.rule.__file__))==spec["decision_sha256"]
    groups=ev.fixtures(temp/"ledger-eval-20261218/fixtures.json")
    comparison=ev.load(ev.OUT/"comparison.json")
    assert ev.load(ev.OUT/"audit.json")["comparison_sha256"]==ev.file_sha(ev.OUT/"comparison.json")
    out=dict(frozen_sha256=LOCK_DIGEST,inputs={},history={},local={},public={},receipts={})
    def read(path):
        out["receipts"][path.relative_to(HERE).as_posix()]=ev.file_sha(path)
        return ev.load(path)
    def previous(profile,suite,rows):
        path=ev.OUT/"evaluation"/profile/(suite+".json")
        assert ev.file_sha(path)==comparison["results_sha256"][path.relative_to(ev.OUT).as_posix()]
        raw=ev.load(path)
        assert raw["signature"]["inputs_sha256"]==ev.fingerprint(rows)
        cut=spec["models"][profile]["cuts"]["primary"]
        shown=raw["results"][str(cut)]
        assert shown["metrics"]==comparison["models"][profile]["primary"][suite]
        return raw,shown
    history,_=ev.historical()
    for n,rows in ev.policy.dev_rows().items():
        out["inputs"][n+"-dev"]=inputs(rows)
    for p in scoring.PROFILES:
        raw,base=previous(p,"history",history)
        cut=spec["models"][p]["cuts"]["primary"]
        if p==PROFILE:
            for name in ("test","tasks"):
                out["inputs"][name]=inputs([r for r in history if r["group"]==name],base["full"])
        checks={}
        for label,modify in (("as_run",{}),("words_disabled",dict(words=False)),("rank_disabled",dict(rank=None))):
            test=[dict(r,docs=[dict(d,**modify) for d in r["docs"]]) for r in history]
            replay=ev.regression(test,raw["logits"],cut)
            if not modify:
                assert replay==base
            checks[label]=replay["metrics"]
        out["history"][p]=checks
    for suite,rows in groups.items():
        raw,base=previous(PROFILE,suite,rows)
        public=suite in ("locomo","lme","pmb")
        out["inputs"][suite]=inputs(rows,None if public else base["shown"])
        if public:
            continue
        local=out["local"][suite]={}
        for p in scoring.PROFILES:
            _,prior=previous(p,suite,rows)
            model=spec["models"][p]
            arms=local[p]=dict(proxy=prior["metrics"])
            for arm in ["full","title_only"]+(["one_hop"] if suite=="synthetic-two-hop" else []):
                cur=read(HERE/"receipts"/f"{p}-{suite}-{arm}.json")
                assert (cur["arm"],cur["suite"],cur["profile"])==(arm,suite,p)
                assert cur["script_sha256"]==ev.file_sha(HERE/"paired.py")
                assert cur["frozen_sha256"]==LOCK_DIGEST and cur["threshold"]==model["cuts"]["primary"]
                assert cur["model_sha256"]==model["model"]["sha256"] and cur["inputs_sha256"]==ev.fingerprint(rows)
                assert cur["source_sha256"]==ev.fingerprint(source(suite))
                result=stats(rows,cur["rows"],suite)
                assert all(cur["metrics"][k]==v for k,v in result["metrics"].items())
                assert result["diagnostics"]["judge_ran"]==len(rows)
                if arm=="full":
                    doc_signature=cur["docs_sha256"]
                if arm=="one_hop":
                    assert doc_signature==cur["docs_sha256"]
                arms[arm]=result
    collected=defaultdict(dict)
    info=spec["models"][PROFILE]
    for suite,part,docs,rows in packs(temp,groups,["locomo","lme","pmb"]):
        record=read(HERE/"public-rows"/f"{suite}-{part}.json")
        assert record["signature"]==dict(script_sha256=ev.file_sha(HERE/"public.py"),frozen_sha256=LOCK_DIGEST,
                        profile=PROFILE,adapter=info["model"]["sha256"],cut=info["cuts"]["primary"],
                        docs=ev.fingerprint(docs),inputs=ev.fingerprint(rows),n=len(docs))
        assert stats(rows,record["rows"],suite)["metrics"]==record["metrics"]
        target=collected[(suite,part if suite=="pmb" else "service")]
        assert target.keys().isdisjoint(record["rows"])
        target.update(record["rows"])
    for (suite,arm),values in collected.items():
        rows=groups[suite]
        _,old=previous(PROFILE,suite,rows)
        new={k:v["shown"] for k,v in values.items()}
        data=out["public"].setdefault(suite,dict(proxy=old["metrics"]))
        data[arm]=dict(**stats(rows,values,suite),paired_vs_proxy=paired(rows,new,old["shown"],suite))
        if suite in ("locomo","lme"):
            data["caps"]={key:{str(cap):ev.evidence(rows,{k:v[:cap] for k,v in got.items()},suite)
                               for cap in (1,2,3,5)} for key,got in [
                                   ("candidate",new),*((peer,{r["key"]:r["peers"][peer] for r in rows})
                                                  for peer in rows[0]["peers"])]}
            data["by_hop"] = ev.evidence(rows,{k:[i for i in v["shown"] if i not in v.get("added",[])]
                                               for k,v in values.items()},suite)
    assert len(out["receipts"])==27+10+102+2
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("temp",type=Path)
    result=review(parser.parse_args().temp)
    path=HERE/"summary.json"
    if path.exists():
        assert ev.load(path)==result
    else:
        ev.save(path,result)
    print("Verified",len(result["receipts"]),"receipts",ev.file_sha(path))
