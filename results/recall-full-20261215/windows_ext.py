"""Windows INT8 evidence test with service batch sizes and the previously seen, fixed inputs."""
from windows_eval import *
@torch.inference_mode()
def main():
    path=assets/'depth-ext-35.json'
    assert sha(path)=='7bae0238ddf1385f854aba3c03a3cd8a321998cd6348e21ee00a5b52f3224e3e'
    pack=load(path)
    assert len(pack['ids'])==7960
    torch.cuda.set_per_process_memory_fraction(2950*2**20/torch.cuda.get_device_properties(0).total_memory)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(SEMANTIC_DB=tmp+'/test.db',SEMANTIC_STORE_ID='development',SEMANTIC_JUDGE_PROFILE='instinct-2b-int8')
        import managed_server
        for d,loc in [(24,here),(4,old)]:
            out=here/f'ext-windows-{d}.json'
            if out.exists():continue
            adapter=loc/'2b/e2.safetensors'
            assert sha(adapter)==load(loc/'2b/e2.json')['sha256']
            _,model,yes,no,dev=instinct.judge('instinct-2b-int8',assets/'instinct-2b-37e8252',adapter)
            rows=[]
            start=time.monotonic()
            for t,key in enumerate(pack['refs']):
                ids,mask=batch_ids(pack,range(20*t,20*t+20))
                y=managed_server._last_logits(model,dict(input_ids=ids,attention_mask=mask),dev,4)
                assert torch.isfinite(y).all()
                rows.append(dict(id=key,gap=(y[:,yes]-y[:,no]).tolist()))
                if t%50==0:print(d,t,round(time.monotonic()-start,2))
            assert len(rows)==398
            save(out,dict(adapter=sha(adapter),depth=d,script=sha(Path(__file__)),epoch=2,
                          input=sha(path),rows=rows,seconds=time.monotonic()-start))
            del model
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            print('done',d)
if __name__=='__main__':main()
