"""Update strokes and risk-table text in matched figure layers, preserving uploaded TIFF pixels elsewhere."""
import argparse, collections, hashlib, io, json, os, re, subprocess, zipfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageChops,ImageFilter
from pypdf import PdfReader,PdfWriter
from pypdf.generic import DecodedStreamObject,NameObject
from reportlab.pdfgen.canvas import Canvas

base=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('archive',type=Path);ap.add_argument('matched_source',type=Path)
a=ap.parse_args();src=a.matched_source
out=base/'主图TIFF'; out.mkdir(exist_ok=True)
work=base/'verification';work.mkdir(exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
blue='0.184 0.435 0.624';green='0.435 0.561 0.306';orange='0.851 0.549 0.188';pink='0.725 0.361 0.439';gray='0.478 0.522 0.553'
styles={green:'[3 1.7]',orange:'[0.9 1.6]',pink:'[3 1.3 0.8 1.3]',gray:'[5 1.8]'}
num=r'[-.\d]+'
def edit(i):
    pdf=PdfReader(src/'PDF_vector'/f'Figure{i}.pdf').pages[0]
    d=pdf.get_contents().get_data().decode('latin1');h=float(pdf.mediabox.height)
    k,_,_,_,gx,gy=map(float,d.split('\n')[1].split()[:-1])
    def loc(x,y,dx=0,dy=0):return (k*(x+dx)+gx,h-(k*(y+dy)+gy))
    count=collections.Counter();baselines={}
    def block(m):
        s=m.group(1); color=next((c for c in [blue,green,orange,pink,gray] if c+' RG' in s),None)
        call=re.search(r'^(/M\d+) Do$',s,re.M)
        if i==1 and call:
            form=pdf['/Resources']['/XObject'][call[1]].get_data().decode('latin1')
            if pink+' RG' in form and '-1.4142 0 m' in form and '0 -1.4142 m' in form:
                count['low_censor']+=1
                return 'q\n'+s.replace(call[0],form.strip().replace(pink,'0.38 0.38 0.38'))+'Q'
        if not color:return m[0]
        def changed(key):count[key]+=1;return 'q\n'+s+'Q'
        tm=re.search(r'^1 0 0 1 ('+num+') ('+num+') Tm$',s,re.M)
        if tm and '/F1 8.32 Tf' in s and color in [pink,blue] and i==1:
            xx,yy=map(float,tm.groups());x,y=loc(xx,yy)
            if 391<y<415 or 536<y<561:
                tj=s.split(' Tm\n')[1].split('[')[1]
                n=len(re.findall(r'\\000[0-9]',tj));assert n in (1,2),(tm[0],tj)
                shift=0 if color==pink else -2
                s=s.replace('/F1 8.32 Tf','/F1 10.7 Tf').replace(tm[0],f'1 0 0 1 {xx-n*.64:.5f} {yy+shift:.5f} Tm')
                if color==pink:s=s.replace(pink,'0.38 0.38 0.38')
                baselines[('OS' if y<420 else 'PFS',color)]=k*(yy+shift)+gy
                return changed('risk')
        mm=re.search(r'^('+num+') ('+num+') m$',s,re.M)
        if not mm:return m[0]
        tx=re.search(r'^1 0 0 1 ('+num+') ('+num+') cm$',s,re.M)
        ox,oy=map(float,tx.groups()) if tx else (0,0)
        xx,yy=map(float,mm.groups());x,y=loc(xx,yy,ox,oy)
        roc=(i==1 and 154<y<226 and (x<150 or x>350)) or (i==5 and 250<y<430 and x<220)
        if roc and color in styles and s.endswith('S\n') and s.count(' l\n')>=2:
            s=s.replace('S\n','0 J\n'+styles[color]+' 0 d\nS\n')
            return changed('roc_'+color)
        if i==1 and (293<y<371 or 438<y<516):
            if color==pink and '1.1 w' in s and s.endswith('S\n') and s.count(' l\n')>15:
                s=s.replace(pink+' RG','0.38 0.38 0.38 RG').replace('S\n','0 J\n[3.5 1.8] 0 d\nS\n')
                return changed('low_KM')
            if color==pink and s.count(' l\n')>30 and '/A6 gs' in s:
                s=s.replace(pink,'0.52 0.52 0.52');return changed('low_CI')
            if x>447 and ' c\n' in s and ' re\n' not in s and s.endswith('B\n') and color in [pink,blue]:
                cy=yy+2
                st='0.38 0.38 0.38 RG\n[2.5 1.5] 0 d' if color==pink else blue+' RG'
                s=s[:mm.start()]+f'{st}\n1.2 w\n{xx-4.3} {cy} m\n{xx+4.3} {cy} l\nS\n'
                return changed('survival_key')
        if i==1 and 587<y<650 and color!=gray and ' c\n' in s and s.endswith('B\n'):
            cy=yy+1.5;r=2
            s=s[:mm.start()]+f'{xx} {cy-r} m\n{xx+r} {cy} l\n{xx} {cy+r} l\n{xx-r} {cy} l\nh\nB\n'
            return changed('adjusted_diamond')
        return m[0]
    sub=re.sub(r'(?m)^q\n((?:(?!^q$|^Q$)[\s\S])*?)^Q$',block,d)
    print('edits',i,count,flush=True)
    for color in [green,orange,pink]+([gray] if i==5 else []):
        assert count['roc_'+color]==(4 if i==1 else 2),color
    if i==1:assert [count[k] for k in ('risk','low_KM','adjusted_diamond','survival_key')]==[64,8,8,4]
    stream=DecodedStreamObject();stream.set_data(sub.encode('latin1'));pdf[NameObject('/Contents')]=stream
    if i==1:
        buf=io.BytesIO();c=Canvas(buf,pagesize=(float(pdf.mediabox.width),h))
        c.setFont('Helvetica',9)
        for (ep,col),y in baselines.items():
            c.setFillColorRGB(*([.38]*3 if col==pink else [.184,.435,.624]));c.drawRightString(43,y,'Low' if col==pink else 'High')
        c.save();buf.seek(0);pdf.merge_page(PdfReader(buf).pages[0])
    w=PdfWriter();w.add_page(pdf);fn=work/f'Figure{i}_edited.pdf';w.write(fn)
    return count,fn

def render(p,key):
    prefix=work/key
    subprocess.run(['pdftoppm','-r','600','-singlefile','-png',str(p),str(prefix)],check=True,stderr=subprocess.DEVNULL,env={**os.environ,'XDG_CACHE_HOME':'/private/tmp/hnscc_fc_cache'})
    with Image.open(prefix.with_suffix('.png')) as im:return im.convert('RGB')

def graft(i,b,c,raw):
    orig=Image.open(io.BytesIO(raw)).convert('RGB');assert orig.size==b.size==c.size
    # Rasterization of embedded fonts can differ between engines. Transfer only
    # neighborhoods of modified strokes; risk rows get a clean full-row replacement.
    diff=ImageChops.difference(b,c);mask=diff.convert('L').point(lambda x:255 if x else 0)
    from PIL import ImageDraw
    from scipy.ndimage import maximum_filter
    mask=Image.fromarray(maximum_filter(np.asarray(mask),size=9))
    if i==1:
        dr=ImageDraw.Draw(mask)
        for top,bottom in [(390,415),(535,561)]:dr.rectangle((0,round(top*600/72),orig.width-1,round(bottom*600/72)),fill=255)
    fin=Image.composite(c,orig,mask)
    actual=np.any(np.array(orig)!=np.array(fin),axis=2)
    bands=[(153,226),(294,371),(389,416),(439,516),(534,562),(585,647)] if i==1 else [(257,429)]
    ok=np.zeros(actual.shape[0],bool)
    for lo,hi in bands:ok[int(lo*600/72):int(hi*600/72)+1]=True
    assert not actual[~ok].any(),np.where(actual[~ok])[0]
    if i==5:assert not actual[:,round(218*600/72):].any()
    fin.save(out/f'Figure{i}.tif',compression='tiff_lzw',dpi=(600,600))
    fin.thumbnail((1100,1450));fin.save(work/f'Figure{i}_proof.png')
    return int(actual.sum())
records=[]
with zipfile.ZipFile(a.archive) as z:
    for i in range(1,7):
        name=f'Figure{i}.tif';raw=z.read('TIFF_upload/'+name)
        assert raw==(src/'TIFF_upload'/name).read_bytes()
        if i in (1,5):
            cnt,pdf=edit(i);b=render(src/'PDF_vector'/f'Figure{i}.pdf',f'baseline{i}');c=render(pdf,f'edited{i}')
            n=graft(i,b,c,raw)
        else:(out/name).write_bytes(raw);n=0;cnt={}
        records.append(dict(figure=i,input_sha256=sha(raw),output_sha256=sha((out/name).read_bytes()),changed_pixels=n,edits=dict(cnt)))
(work/'checks.json').write_text(json.dumps(records,indent=2))

