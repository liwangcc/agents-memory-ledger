"""Run paired W16A16/W8A16 through the same native 4060 scoring path and window."""
import sys
import os
import tempfile
import time
from pathlib import Path
from candidate import register, ASSETS, BASE, SRC, HERE, sha, read

sys.path.insert(0, str(HERE.parent/'recall-depth-20261215'))
from prefix import read_data, batch_ids, torch, transformers, save
from val import batches


@torch.inference_mode()
def main(bits):
    assert bits in (8, 16) and '4060' in torch.cuda.get_device_name()
    cap = 3100 if bits == 8 else 3630
    torch.cuda.set_per_process_memory_fraction(cap * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    profile = 'instinct-2b-int8' if bits == 8 else 'instinct-2b-bf16'
    data = read_data(ASSETS/'compare-2b-20261214', '2b', 'dev')
    module, adapter = register('2b')
    window = module.BATCH['instinct-2b-int8']
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(SEMANTIC_DB=tmp+'/test.db', SEMANTIC_STORE_ID='development',
                          SEMANTIC_JUDGE_PROFILE=profile)
        import managed_server
        start = time.monotonic()
        _, model, yes, no, dev = module.judge(profile, BASE['2b'], adapter)
        packed = sum(isinstance(m, module.Int8Linear) for m in model.modules())
        adapted = sum(isinstance(m, module.Adapted) for m in model.modules())
        assert packed == (150 if bits == 8 else 0) and adapted == 72
        meta = dict(adapter=sha(adapter), profile=profile, window=window, bits=bits, epoch=2,
                    packed=packed, adapted=adapted, gpu=torch.cuda.get_device_name(),
                    code={p.name: sha(p) for p in (Path(__file__), HERE/'candidate.py',
                          SRC/'instinct.py', SRC/'managed_server.py')},
                    versions=[torch.__version__, transformers.__version__],
                    load_seconds=time.monotonic()-start)
        print('ready', profile, packed, adapted, window)
        def gaps(packet, indices):
            ids, mask = batch_ids(packet, indices)
            out = managed_server._last_logits(model, dict(input_ids=ids, attention_mask=mask), dev, window)
            return out[:, yes] - out[:, no]
        path = HERE/f'windows-{bits}.json'
        if not path.exists():
            start = time.monotonic()
            rows = []
            for i, b in enumerate(batches(data)):
                rows.append(gaps(data, b))
                if i % 100 == 0:
                    print('dev', bits, i, round(time.monotonic()-start, 1))
            result = torch.cat(rows)
            assert len(rows)==513 and result.shape==(5739,) and torch.isfinite(result).all()
            save(path, dict(**meta, batches=len(rows), data=sha(ASSETS/'compare-2b-20261214/dev.json'),
                            seconds=time.monotonic()-start, scores=result.tolist(),
                            reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        assert read(path)['adapter'] == meta['adapter']
        ext = HERE/f'windows-ext-{bits}.json'
        if bits == 8 and not ext.exists():
            source = ASSETS/'depth-ext-35.json'
            assert sha(source) == '7bae0238ddf1385f854aba3c03a3cd8a321998cd6348e21ee00a5b52f3224e3e'
            pack = read(source)
            assert len(pack['ids']) == 7960 and len(pack['refs']) == 398
            rows = []
            start = time.monotonic()
            for i, key in enumerate(pack['refs']):
                y = gaps(pack, range(i*20, (i+1)*20))
                assert torch.isfinite(y).all()
                rows.append(dict(id=key, gap=y.tolist()))
                if i % 50 == 0:
                    print('external', bits, i, round(time.monotonic()-start, 1))
            save(ext, dict(**meta, input=sha(source), rows=rows, seconds=time.monotonic()-start))
        print('complete', bits)


if __name__ == '__main__':
    main(int(sys.argv[1]))
