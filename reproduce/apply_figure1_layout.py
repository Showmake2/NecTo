"""Apply the selected editable OOXML final layout after rebuilding its artwork.

The original Python component builders precede final manual typography/placement
edits. The saved native XML is the explicit source of those final edits.
"""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from xml.etree import ElementTree as E
import hashlib,json
from io import BytesIO
from PIL import Image

def pixel_signature(blob):
    image=Image.open(BytesIO(blob)).convert('RGBA')
    return str(image.size)+':'+hashlib.sha256(image.tobytes()).hexdigest()

def apply(stage):
    work=stage/'work';ppt=stage/'output/NecTo_Figure1_editable.pptx'
    with ZipFile(ppt) as z:parts={n:z.read(n) for n in z.namelist() if not n.endswith('/')}
    expected=json.loads((work/'selected_media_hashes.json').read_text('utf8'))
    expected_pixels=json.loads((work/'selected_media_pixels.json').read_text('utf8'))
    # Image numbering can change when the original deck was saved. Match exact
    # payload hashes, then restore the selected numbering without resampling.
    # PNG compression bytes differ across zlib/platform builds. If encoded bytes
    # differ, require exact decoded RGBA dimensions/pixels; never relax pixels.
    media_by_hash={hashlib.sha256(blob).hexdigest():blob for name,blob in parts.items() if name.startswith('ppt/media/')}
    media_by_pixels={pixel_signature(blob):blob for name,blob in parts.items() if name.startswith('ppt/media/')}
    exact_bytes=0;pixel_matches=0
    for name,h in expected.items():
        if h in media_by_hash:
            parts[name]=media_by_hash[h];exact_bytes+=1
        else:
            signature=expected_pixels[name]
            if signature not in media_by_pixels:
                raise ValueError('Selected artwork pixels differ: '+name)
            parts[name]=media_by_pixels[signature];pixel_matches+=1
    selectedrels=(work/'selected_slide_relationships.xml').read_bytes()
    ns={'r':'http://schemas.openxmlformats.org/package/2006/relationships'}
    a=E.fromstring(parts['ppt/slides/_rels/slide1.xml.rels']);b=E.fromstring(selectedrels)
    am={x.get('Id'):(x.get('Type'),x.get('Target')) for x in a}
    bm={x.get('Id'):(x.get('Type'),x.get('Target')) for x in b}
    nonimage=lambda mapping:sorted(v for v in mapping.values() if not v[0].endswith('/image'))
    assert nonimage(am)==nonimage(bm),'Selected layout non-image relationships differ'
    parts['ppt/slides/slide1.xml']=(work/'selected_slide.xml').read_bytes()
    parts['ppt/slides/_rels/slide1.xml.rels']=selectedrels
    with ZipFile(ppt,'w',ZIP_DEFLATED) as z:
        for name,blob in parts.items():z.writestr(name,blob)
    # Only the fully selected manuscript layout is a render target here.
    jobs=work/'render_jobs.json'
    if jobs.exists():jobs.write_text(json.dumps([j for j in json.loads(jobs.read_text('utf8')) if j['name']=='full'],indent=2),encoding='utf8')
    (stage/'qa/selected_layout_application.json').write_text(json.dumps(dict(
        passed=True,illustration_payload_hashes_verified=exact_bytes,
        decoded_pixel_fallbacks_verified=pixel_matches,illustrations_verified=len(expected),
        nonimage_relationship_mapping_equal=True,image_payloads_remapped_by_exact_hash=(pixel_matches==0),selected_native_slide_xml_sha256=hashlib.sha256(parts['ppt/slides/slide1.xml']).hexdigest(),
        source='Selected final editable OOXML preserves author adjustments after the component builders.'),indent=2),encoding='utf8')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',type=Path);apply(p.parse_args().stage)
