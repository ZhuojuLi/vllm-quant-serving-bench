# data/

质量评测语料 `wikitext2_test.txt` 不进仓库（1.3MB），用以下命令重新生成：

```bash
python3 -c "
from datasets import load_dataset
ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')
texts = [t for t in ds['text'] if t.strip()]
open('wikitext2_test.txt', 'w').write('\n\n'.join(texts))
"
```

口径说明：取 wikitext-2 test 全部非空行，以 `\n\n` 拼接（与 quality_vllm.py / ppl_crosscheck_hf.py 读取逻辑一致）。
