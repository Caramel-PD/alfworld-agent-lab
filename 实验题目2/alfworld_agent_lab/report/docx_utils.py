"""Document styles and native editable Word equations, verified via rendering."""
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.style import WD_STYLE_TYPE

BLACK=RGBColor(0,0,0)

def strip_borders(element):
    for border in list(element.iter(qn('w:pBdr'))):
        border.getparent().remove(border)

def clean_document():
    d=Document();section=d.sections[0]
    section.page_width=Inches(8.5);section.page_height=Inches(11)
    section.left_margin=section.right_margin=Inches(.88)
    section.top_margin=Inches(.75);section.bottom_margin=Inches(.72)
    for style in d.styles:
        strip_borders(style.element)
        try:
            style.font.color.rgb=BLACK;style.font.name='Times New Roman'
            style.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'SimSun')
        except AttributeError:pass
    normal=d.styles['Normal'];normal.font.size=Pt(11)
    normal.paragraph_format.line_spacing=1.28;normal.paragraph_format.space_after=Pt(6)
    for name,size in [('Title',23),('Subtitle',12),('Heading 1',15),('Heading 2',12)]:
        style=d.styles[name];style.font.size=Pt(size);style.font.color.rgb=BLACK;style.font.italic=False
        style.paragraph_format.space_before=Pt(13 if name.startswith('Heading') else 0)
        style.paragraph_format.space_after=Pt(7);style.font.bold=name.startswith('Heading')
    for name,size in [('Caption',10),('Small Text',9.5),('Code',9)]:
        style=d.styles[name] if name in d.styles else d.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
        style.font.size=Pt(size);style.font.color.rgb=BLACK
        style.paragraph_format.line_spacing=1.15;style.paragraph_format.space_after=Pt(5)
        if name=='Code':style.font.name='Consolas'
    footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    run=footer.add_run();run.font.size=Pt(9)
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');run._r.addnext(field)
    d.core_properties.title='基于ALFWorld的智能体事件触发式推理'
    d.core_properties.subject='机器学习课程实验报告'
    d.core_properties.author=''
    return d

def paragraph(d,text,style=None):
    p=d.add_paragraph(text,style)
    strip_borders(p._p)
    return p

def caption(d,text):
    p=paragraph(d,text,'Caption');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    return p

def picture(d,path,caption_text,width=6.35):
    p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(path),width=Inches(width))
    caption(d,caption_text)

def table(d,headers,rows,widths=None,alignments=None):
    if alignments is not None and len(alignments)!=len(headers):raise ValueError('One alignment is required per table column')
    alignment_values={'left':WD_ALIGN_PARAGRAPH.LEFT,'center':WD_ALIGN_PARAGRAPH.CENTER,'right':WD_ALIGN_PARAGRAPH.RIGHT}
    t=d.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    if widths:
        for cell,width in zip(t.rows[0].cells,widths):cell.width=Inches(width)
        for col,width in zip(t.columns,widths):col.width=Inches(width)
    for cell,text in zip(t.rows[0].cells,headers):cell.text=str(text)
    pr=t.rows[0]._tr.get_or_add_trPr();repeat=OxmlElement('w:tblHeader');pr.append(repeat)
    for data in rows:
        row=t.add_row()
        for i,(cell,value) in enumerate(zip(row.cells,data)):
            cell.text=str(value)
            if widths:cell.width=Inches(widths[i])
    for j,row in enumerate(t.rows):
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for i,cell in enumerate(row.cells):
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr=cell._tc.get_or_add_tcPr()
            shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'244D57' if j==0 else ('F1F5F6' if j%2==0 else 'FFFFFF'));tcpr.append(shade)
            borders=OxmlElement('w:tcBorders')
            for side in ['top','left','bottom','right']:
                el=OxmlElement('w:'+side);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
            tcpr.append(borders)
            margins=OxmlElement('w:tcMar')
            for side in ['top','left','bottom','right']:
                el=OxmlElement('w:'+side);el.set(qn('w:w'),'85');el.set(qn('w:type'),'dxa');margins.append(el)
            tcpr.append(margins)
            for p in cell.paragraphs:
                p.paragraph_format.space_before=Pt(1);p.paragraph_format.space_after=Pt(2);p.paragraph_format.line_spacing=1.12
                p.alignment=alignment_values[alignments[i]] if alignments else (WD_ALIGN_PARAGRAPH.LEFT if i==0 else WD_ALIGN_PARAGRAPH.CENTER)
                for run in p.runs:
                    run.font.size=Pt(10);run.font.bold=j==0;run.font.color.rgb=RGBColor(255,255,255) if j==0 else BLACK
                    run.font.name='Times New Roman';run._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'),'SimSun')
    d.add_paragraph().paragraph_format.space_after=Pt(0)
    return t

def mr(text):
    r=OxmlElement('m:r');t=OxmlElement('m:t');t.set(qn('xml:space'),'preserve');t.text=text;r.append(t);return r

def sub(base,index):
    element=OxmlElement('m:sSub');e=OxmlElement('m:e');e.append(mr(base));s=OxmlElement('m:sub');s.append(mr(index));element.extend([e,s]);return element

def frac(numerator,denominator):
    element=OxmlElement('m:f');num=OxmlElement('m:num');den=OxmlElement('m:den')
    for item in numerator:num.append(item)
    for item in denominator:den.append(item)
    element.extend([num,den]);return element


def overbar(base):
    element=OxmlElement('m:bar');properties=OxmlElement('m:barPr')
    position=OxmlElement('m:pos');position.set(qn('m:val'),'top');properties.append(position)
    expression=OxmlElement('m:e');expression.append(mr(base))
    element.extend([properties,expression]);return element

def sigma(term):
    nary=OxmlElement('m:nary');pr=OxmlElement('m:naryPr')
    char=OxmlElement('m:chr');char.set(qn('m:val'),'∑');pr.append(char)
    loc=OxmlElement('m:limLoc');loc.set(qn('m:val'),'undOvr');pr.append(loc)
    low=OxmlElement('m:sub');low.append(mr('i=1'))
    high=OxmlElement('m:sup');high.append(mr('N'))
    expr=OxmlElement('m:e');expr.append(term);nary.extend([pr,low,high,expr]);return nary

def equation(d,kind,number):
    p=d.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before=Pt(6);p.paragraph_format.space_after=Pt(9)
    math=OxmlElement('m:oMath')
    if kind=='metrics':
        items=[mr('SR = '),frac([sigma(sub('s','i'))],[mr('N')]),mr(' ,    '),overbar('C'),mr(' = '),frac([sigma(sub('c','i'))],[mr('N')])]
    elif kind=='trigger':items=[sub('u','t'),mr(' = 𝟙['),sub('E','t'),mr(' ≠ ∅  ∨  '),sub('P','t'),mr(' = ∅]')]
    elif kind=='decomposition':
        items=[frac([sub('C','E')],[sub('C','R')]),mr(' = '),frac([sub('S','E')],[sub('S','R')]),mr(' × '),frac([frac([sub('C','E')],[sub('S','E')])],[frac([sub('C','R')],[sub('S','R')])])]
    else:raise ValueError(kind)
    for item in items:math.append(item)
    p._p.append(math)
    p.add_run('     ('+str(number)+')')
    return p

def final_sanitize(d):
    for style in d.styles:strip_borders(style.element)
    for p in d.paragraphs:
        strip_borders(p._p)
        if p.style.name in ['Title','Subtitle','Heading 1','Heading 2']:
            for run in p.runs:run.font.color.rgb=BLACK
