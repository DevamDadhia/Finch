"""Finch PDF reports. Run from the Finch project root with --install."""
from pathlib import Path
from datetime import datetime
from xml.sax.saxutils import escape
import math
import re
import sys
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                 Image, PageBreak, KeepTogether)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

INK = '#182544'
PURPLE = '#5C45BE'
MUTED = '#465676'
PALE = '#F0EEFF'
W, H = A4
CONTENT = W - 96
REG, BOLD = 'Helvetica', 'Helvetica-Bold'
for folder, regular, bold in [('C:/Windows/Fonts','arial.ttf','arialbd.ttf'),
        ('/usr/share/fonts/truetype/dejavu','DejaVuSans.ttf','DejaVuSans-Bold.ttf')]:
    if all((Path(folder)/f).exists() for f in (regular,bold)):
        pdfmetrics.registerFont(TTFont('FinchBody',str(Path(folder)/regular)))
        pdfmetrics.registerFont(TTFont('FinchBold',str(Path(folder)/bold)))
        REG,BOLD='FinchBody','FinchBold'
        break


def paragraph(value, size=10, color=INK, bold=False, **kw):
    text = re.sub(r'[\x00-\x08\x0b-\x1f]', ' ', str(value))
    style = ParagraphStyle('text',fontName=BOLD if bold else REG,fontSize=size,
            leading=size*1.43,textColor=colors.HexColor(color),**kw)
    return Paragraph(escape(text).replace('\n','<br/>'),style)


def integer(value):
    return f'{value:,}' if isinstance(value,int) else 'Unavailable'


def score(value):
    return f'{value:.4f}' if isinstance(value,(float,int)) and math.isfinite(value) else 'N/A'


def render_pdf(state, report, destination):
    dest = Path(destination)
    title = str(state.get('title') or 'Machine learning experiment')
    task = int(state['task_id'])
    dataset = state.get('selected_dataset') or {}
    profile = state.get('data_profile') or {}
    quality = report.get('data_quality') or {}
    leakage = report.get('leakage_analysis') or {}
    validation = report.get('validation') or {}
    meta = report.get('reproducibility') or {}
    fingerprint = report.get('dataset_fingerprint') or {}
    metrics = report['performance']
    winner = report['best_model']
    story = []
    def frame(c,doc):
        c.saveState()
        c.setFillColor(colors.HexColor(PURPLE))
        c.rect(0,H-5,W,5,fill=1,stroke=0)
        c.setFont(BOLD,15)
        c.drawString(48,H-42,'Finch')
        c.setFillColor(colors.HexColor(MUTED))
        c.setFont(BOLD,8)
        c.drawRightString(W-48,H-40,f'RESEARCH REPORT    /    TASK {task:03d}')
        c.setStrokeColor(colors.HexColor('#DADFEF'))
        for y in (H-55,46):
            c.line(48,y,W-48,y)
        c.setFont(REG,8)
        c.drawString(48,29,'Finch AI Research Lab   /   '+str(report.get('generated_at',''))[:10])
        c.drawRightString(W-48,29,f'Page {doc.page}')
        c.restoreState()
    def heading(number, label):
        story.extend([paragraph(number,9,PURPLE,True,keepWithNext=1),Spacer(1,5),
                      paragraph(label,22,INK,True,keepWithNext=1),Spacer(1,12)])
    def sub(label):
        story.extend([Spacer(1,10),paragraph(label,13,INK,True,keepWithNext=1),Spacer(1,5)])
    def body(text):
        story.extend([paragraph(text,10,MUTED),Spacer(1,6)])
    def table(rows,widths,highlight=None):
        cells=[]
        for i,row in enumerate(rows):
            cells.append([paragraph(v,8.4,'#FFFFFF' if not i else INK,
                         i==0 or i==highlight or j==0) for j,v in enumerate(row)])
        t=Table(cells,colWidths=[CONTENT*v for v in widths],repeatRows=1,splitInRow=1)
        rules=[('BACKGROUND',(0,0),(-1,0),colors.HexColor(INK)),
               ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F5F7FC'),colors.white]),
               ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),8),
               ('BOTTOMPADDING',(0,0),(-1,-1),8)]
        if highlight:
            rules.append(('BACKGROUND',(0,highlight),(-1,highlight),colors.HexColor(PALE)))
        t.setStyle(TableStyle(rules))
        story.extend([t,Spacer(1,7)])

    heading('01   /   EXPERIMENT SUMMARY',title)
    body(state.get('problem_description') or 'Binary classification')
    card=Table([[paragraph('SELECTED MODEL',8,PURPLE,True),paragraph('MEAN CV F1',8,PURPLE,True),
                  paragraph('TEST F1',8,PURPLE,True)],
                [paragraph(winner,13,INK,True),paragraph(score(metrics['cross_validation_f1']),16,INK,True),
                  paragraph(score(metrics['test_f1']),16,INK,True)]],
               colWidths=[CONTENT*.49,CONTENT*.255,CONTENT*.255])
    card.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor(PALE)),
                   ('LEFTPADDING',(0,0),(-1,-1),12),('TOPPADDING',(0,0),(-1,0),12),
                   ('BOTTOMPADDING',(0,1),(-1,1),12)]))
    story.extend([Spacer(1,7),card])
    sub('Model comparison')
    rows=[['Model','CV F1','CV SD','Accuracy','Precision','Recall','Test F1','ROC AUC']]
    selected=None
    for item in report['model_comparison']:
        if item['model']==winner:
            selected=len(rows)
        rows.append([item['model'].replace('Tuned ', '')]+[score(item.get(k)) for k in
              ('cv_f1_mean','cv_f1_std','test_accuracy','test_precision','test_recall','test_f1_score','test_roc_auc')])
    table(rows,[.205,.102,.101,.125,.12,.102,.115,.13],selected)
    body('Finch selected the model with the highest mean cross-validation F1 on the training data. Accuracy, precision, recall, test F1 and ROC AUC use the held-out test set.')
    sub('How to interpret the results')
    body(f'Finch scored predictions against positive label {state["positive_label"]} in {state["target_column"]}. The selected model achieved precision of {score(metrics["test_precision"])} and recall of {score(metrics["test_recall"])}.')
    if (quality.get('target_analysis') or {}).get('imbalanced'):
        body('Class imbalance can make accuracy misleading. Compare precision and recall with the costs of false alarms and missed positive cases.')
    if validation.get('passed') is False or leakage.get('potential_leakage_detected'):
        body('Review the flagged validation or leakage checks before relying on this ranking.')
    body(report.get('recommendation') or 'Validate on independent data before deployment.')

    story.append(PageBreak())
    heading('02   /   DATA AND METHODS','Dataset and validation')
    table([['Dataset information','Observed value'],
           ['Source',str(dataset.get('source','Local'))+' / '+str(dataset.get('id') or dataset.get('title') or 'Unavailable')],
           ['Dimensions',integer(report.get('dataset_rows'))+' rows, '+integer(profile.get('columns'))+' columns'],
           ['Target',f'{state["target_column"]}   /   Positive label {state["positive_label"]}'],
           ['Duplicate rows',integer(quality.get('duplicate_rows'))],
           ['Missing cells',integer(sum(quality['missing_values'].values())) if quality.get('missing_values') is not None else 'Unavailable']],
          [.32,.68])
    dist=(quality.get('target_analysis') or {}).get('class_distribution',{})
    if dist:
        body('Class distribution    '+'     /     '.join(f'{key} = {value}%' for key,value in dist.items()))
    sub('Data quality and leakage')
    for msg in quality.get('quality_warnings',[]): body(msg)
    if leakage.get('potential_leakage_detected') is False:
        body('The automated column checks flagged no target leakage. They cannot rule out overlap between the training and test sets.')
    for key in ('identifier_columns','duplicate_target_columns','suspicious_columns'):
        if leakage.get(key): body(key.replace('_',' ').capitalize()+' - '+', '.join(map(str,leakage[key])))
    sub('Training and validation')
    body('Finch dropped rows missing a target, excluded RowNumber, CustomerId and Surname where present, and used a stratified 80/20 split. Each training fold fitted median imputation and scaling for numeric features, plus mode imputation and one-hot encoding for categorical features.')
    body(f'The models used balanced class weights. Finch used {meta.get("cv_folds",5)} stratified folds and random seed {meta.get("random_seed",42)}. It reused the tuning folds for model comparison, so the cross-validation score may be optimistic.')
    if validation.get('checks'):
        failed=[k.replace('_',' ') for k,v in validation['checks'].items() if not v]
        body('Failed report checks - '+', '.join(failed) if failed else 'All recorded report checks passed.')
    for msg in validation.get('warnings',[]): body(msg)
    story.append(PageBreak())
    heading('03   /   REPRODUCIBILITY','Optimization and evidence')
    rows=[['Model','Trials','Best CV F1','Selected hyperparameters']]
    for key,study in report.get('optimization',{}).items():
        rows.append([key.replace('_',' ').title(),study.get('trials','N/A'),score(study.get('best_cv_f1')),
                    '\n'.join(f'{k} = {v}' for k,v in study.get('best_params',{}).items()) or 'Unavailable'])
    if len(rows)>1: table(rows,[.24,.12,.16,.48])
    sub('Cross-validation F1 by fold')
    folds=[['Model','Fold scores in execution order']]
    for m in report['model_comparison']:
        folds.append([m['model'],'   /   '.join(score(v) for v in m.get('cv_f1_scores',[])) or 'Unavailable'])
    table(folds,[.38,.62])
    sub('Dataset fingerprint')
    body(fingerprint.get('file_name','File name unavailable').replace(chr(92),'/').split('/')[-1])
    body('SHA-256   '+str(fingerprint.get('sha256') or 'Unavailable'))
    sub('Limitations')
    for msg in report.get('limitations',[]): body(msg)
    plots=state.get('evaluation_paths') or {}
    available=[(label,Path(plots[k])) for k,label in (
        ('confusion_matrix','Confusion matrix'),('roc_curve','ROC curve'),
        ('precision_recall_curve','Precision and recall'),('feature_importance','Feature importance'))
        if plots.get(k) and Path(plots[k]).is_file()]
    for index,(label,path) in enumerate(available):
        if index%2==0:
            story.append(PageBreak())
            heading(f'{4+index//2:02d}   /   MODEL EVALUATION',winner)
        img=Image(str(path))
        factor=min(CONTENT/img.imageWidth,253/img.imageHeight)
        img.drawWidth=img.imageWidth*factor
        img.drawHeight=img.imageHeight*factor
        story.append(KeepTogether([paragraph(label,11,PURPLE,True),Spacer(1,4),img,Spacer(1,12)]))
    temp=dest.with_suffix('.part')
    try:
        SimpleDocTemplate(str(temp),pagesize=A4,title=title,author='Finch AI Research Lab',
              leftMargin=42,rightMargin=42,topMargin=65,bottomMargin=52).build(
              story,onFirstPage=frame,onLaterPages=frame)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return str(dest.resolve())


def install():
    root=Path.cwd()
    target=root/'backend/services/pdf_report.py'
    gen=target.with_name('code_generator.py')
    orch=root/'backend/agents/orchestrator.py'
    req=root/'backend/requirements.txt'
    if target.exists(): raise SystemExit('PDF service already exists. No changes made.')
    if not all(p.exists() for p in (gen,orch,req)):
        raise SystemExit('Run from the Finch root after installing code_generator.py.')
    old={p:p.read_bytes() for p in (gen,orch,req)}
    src={p:b.decode('utf-8-sig').replace('\r\n','\n') for p,b in old.items()}
    def patch(p,key,replacement):
        if src[p].count(key)!=1: raise SystemExit(f'Unexpected code in {p.name}. No changes made.')
        src[p]=src[p].replace(key,replacement)
    key='        paths["exports"] = state["model_exports"]'
    patch(orch,key,'''        from pathlib import Path
        from backend.services.pdf_report import render_pdf

        exports = dict(state["model_exports"])
        pdf_path = Path(exports["research_pipeline.py"]).with_name("research_report.pdf")
        try:
            exports["research_report.pdf"] = render_pdf(state, report, pdf_path)
        except Exception as pdf_error:
            emit("pdf_failed", "PDF export failed. Other results remain available.",
                 "warning", {"error_type": type(pdf_error).__name__})
        else:
            emit("pdf_saved", "PDF research report generated", "completed",
                 {"filename": "research_report.pdf"})
        paths["exports"] = exports''')
    patch(gen,'"best_model.joblib", "requirements.txt"}','"best_model.joblib", "requirements.txt", "research_report.pdf"}')
    patch(gen,'media_type="application/octet-stream"',
          'media_type="application/pdf" if filename == "research_report.pdf" else "application/octet-stream"')
    app=root/'frontend/app.js'
    api=root/'frontend/api.js'
    if not app.is_file() or not api.is_file():
        raise SystemExit('Missing frontend files. No changes made.')
    for p in (app,api):
        old[p]=p.read_bytes()
        src[p]=old[p].decode('utf-8-sig').replace('\r\n','\n')
    patch(api,'export const FinchAPI = {','''export const FinchAPI = {
    async downloadResearchPDF(taskId) {
        const res = await fetch(`${API_CONFIG.baseUrl}/research-tasks/${taskId}/exports/research_report.pdf`);
        if (res.status === 404) throw new Error('No PDF saved for this run. PDF export applies to new successful runs.');
        if (!res.ok || !res.headers.get('content-type')?.includes('application/pdf')) {
            throw new Error('PDF download failed. Check the Finch server.');
        }
        const url = URL.createObjectURL(await res.blob());
        const link = document.createElement('a');
        link.href = url;
        link.download = `Finch-task-${taskId}.pdf`;
        document.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 30000);
    },''')
    if "reportsContainer" not in src[app]:
        raise SystemExit('Reports container changed. No files edited.')
    patch(app,'function renderReportsView() {','''function renderReportsView() {
    const taskId = Number($('#repTaskSelect')?.value || state.activeTaskId);
    let button = document.getElementById('finchPdfDownload');
    const container = $('#reportsContainer');
    if (container && !button) {
        button = document.createElement('button');
        button.id = 'finchPdfDownload';
        button.type = 'button';
        button.className = 'btn-primary btn-sm';
        button.style.marginBottom = '16px';
        button.textContent = 'Download latest PDF';
        container.before(button);
    }
    if (button) {
        button.hidden = !taskId;
        button.onclick = async () => {
            button.disabled = true;
            try {
                await FinchAPI.downloadResearchPDF(taskId);
            } catch (err) {
                toast(err.message, 'error');
            } finally {
                button.disabled = false;
            }
        };
    }
    return renderFinchReportContent();
}

function renderFinchReportContent() {''')
    if "async function renderReportsView() {" in src[app]:
        patch(app, 'function renderFinchReportContent() {', 'async function renderFinchReportContent() {')
    if not re.search(r'(?im)^\s*reportlab\b',src[req]):
        src[req]=src[req].rstrip()+'\nreportlab>=4.2,<5\n'
    for p in (gen,orch): compile(src[p],str(p),'exec')
    backup=root/'artifacts'/('before_pdf_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    backup.mkdir(parents=True)
    for p,b in old.items(): (backup/p.name).write_bytes(b)
    try:
        target.write_bytes(Path(__file__).read_bytes())
        for p in src: p.write_text(src[p],encoding='utf-8')
    except Exception:
        for p,b in old.items(): p.write_bytes(b)
        target.unlink(missing_ok=True)
        raise
    print('PDF export installed. Backup:',backup)


if __name__=='__main__':
    if sys.argv[1:]!=['--install']: raise SystemExit('Use --install from the Finch root.')
    install()
