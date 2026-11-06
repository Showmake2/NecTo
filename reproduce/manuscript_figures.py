"""Export hash-verified current manuscript layouts, without claiming a redraw."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1]

def export_references(output,results,with_supplements=True):
    seal=json.loads((ROOT/'data/results/manuscript_versions.json').read_text('utf-8'))
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for item in seal['figures']:
        if item['result'] not in results or (not with_supplements and item['role']=='supplementary'):continue
        for suffix in ['png','pptx']:
            p=ROOT/item[suffix];digest=hashlib.sha256(p.read_bytes()).hexdigest()
            assert digest==item[suffix+'_sha256'],str(p)
            dest=output/f"result_{item['result']:02}"/p.name;dest.parent.mkdir(exist_ok=True)
            shutil.copy2(p,dest)
        rows.append({'key':item['key'],'result':item['result'],'name':item['name'],'png_sha256':item['png_sha256'],'pptx_sha256':item['pptx_sha256']})
    receipt={'word_sha256':seal['word_sha256'],'mode':'verified frozen final layout export; not freshly generated scientific plots','figures':rows}
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return receipt
