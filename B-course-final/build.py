"""Generate the course shortlist from the verified B snapshot without changing the source files."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

out = Path(__file__).resolve().parent
base = out.parents[1] / 'backups/member-B-20261222-1326'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))


tasks = ['CHASE_DB1', 'Duke DME', 'Ultrasound', 'OCTA-500 3M FAZ']
versions = {'nnU-Net 2D': [15, 16, 17, 50], 'SegFormer-B2': [41, 42, 45, 53],
            'U-Net': [1, 2, 3, 48], 'U-Net++': [19, 20, 32, 51]}
roles = ['主模型', 'Transformer 对照', '经典 CNN 基线', '改进与消融']
idx = {int(r['experiment'][-3:]): r for r in read_csv(base/'experiments.csv') if r['status']=='test'}
prior = {int(r['experiment'][-3:]): r for r in read_csv(out.parent/'B-final-4x5-FAZ/test_metrics.csv')}
manifest = json.loads((base/'remote.json').read_bytes())['items']


def load_json(path):
    raw = (base/path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest[path.removeprefix('snapshot/')][1]
    return json.loads(raw)


def table(headers, values, best=()):
    winners = {j:max(r[j] for r in values) for j in best}
    content = '<div class="wide"><table><thead><tr>' + ''.join(f'<th>{t}</th>' for t in headers) + '</tr></thead><tbody>'
    for row in values:
        content += '<tr>'
        for j, val in enumerate(row):
            text = f'{val:.4f}' if isinstance(val, float) else str(val)
            content += ('<td class="best">' if winners.get(j)==val else '<td>') + text + '</td>'
        content += '</tr>'
    return content + '</tbody></table></div>'


metrics = ['dice', 'iou', 'precision', 'recall', 'hd95']
selected = {}
overview = []
for (model, ids), role in zip(versions.items(), roles):
    for task, i in zip(tasks, ids):
        r = idx[i]
        src = prior[i]
        assert (src['dataset'],src['model']) == (task,model)
        cfg = load_json(r['config'])
        s = load_json(r['summary_or_status'])
        a = s['all']
        assert (base/r['weight']).is_file()
        assert cfg['checkpoint_sha256']==r['weight_sha256']==manifest[r['weight'].removeprefix('snapshot/')][1]
        values = {k:a['metrics'][k]['patient_macro'] for k in metrics}
        assert all(abs(float(src[k])-v)<1e-10 for k,v in values.items())
        selected[i] = dict(role=role,dataset=task,model=model,experiment=r['experiment'],
            best_epoch=int(Path(r['weight']).stem.split('-')[-1]),images=a['n_images'], patients=a['n_patients'],
            **values,hd95_valid_images=a['metrics']['hd95']['n_valid_images'],positive_dice=s['gt_positive']['metrics']['dice']['patient_macro'],
            negative_fp=a['n_negative_false_positives'],negative_images=int(src['negative_images']),positive_empty=a['n_complete_misses'],
            positive_images=int(src['positive_images']),positive_zero_overlap=int(src['positive_zero_overlap']),
            threshold=cfg['threshold'],min_area_px=cfg.get('min_area',0),gate=cfg.get('gate',0),
            patch=cfg.get('tile_size') or 'x'.join(map(str,cfg['patch'])),stride_px=cfg.get('tile_stride',''),
            step_fraction=cfg.get('step_fraction',''),mirror_tta=cfg.get('mirror_tta',''),
            config=r['config'],weight=r['weight'],sha256=r['weight_sha256'],summary=r['summary_or_status'])
    scores = [selected[i]['dice'] for i in ids]
    overview.append([model,role,*scores,mean(scores)])

assert len(selected)==16 and sum(r['images'] for r in selected.values())==4*883
assert load_json('snapshot/project/experiments/B_UNetPlusPlus_US_ablation_034_040/selection.json')['selected']==32
doc = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>微小结构分割 · B 组最终选型</title>
<style>
*{box-sizing:border-box}body{background:#f6f8fa;color:#163249;font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif;max-width:1120px;margin:auto;padding:30px 4% 54px}header{border-top:5px solid #007361;padding-top:18px}small,a,b{color:#00695b;font-weight:650}h1{font-size:30px;margin:5px 0}h2{font-size:21px;margin:25px 0 9px}h3{margin:14px 0 6px}p{margin:7px 0 13px;color:#40586b}aside{background:#e2f3ec;padding:12px 18px;border-left:4px solid #02725f}.wide{overflow:auto;border:1px solid #dae4e9;border-radius:8px;margin-bottom:12px}table{width:100%;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}td,th{text-align:right;padding:8px 12px;background:white;border-bottom:1px solid #e2eaf0}th{color:white;background:#183951;font-weight:500}td:first-child,th:first-child{text-align:left;position:sticky;left:0;font-weight:650}.best{color:#034c41;background:#cef0df;font-weight:700}footer{border-top:1px solid #cfdae4;padding-top:12px;font-size:13px}section{break-inside:avoid}nav{display:flex;gap:20px;flex-wrap:wrap}@media print{body{background:white;padding:0;font-size:11px}nav{display:none}h1{font-size:22px}h2{font-size:15px}td,th{font-size:10px;padding:4px;color:#132f48}th{background:#e7edf2}.wide{overflow:visible}.best{text-decoration:underline}#detail{break-before:page}}
</style><header><small>计算机视觉课程实践 · 第六题　/　成员 B</small>
<h1>微小结构分割 · 最终模型选择</h1>
<p>建议用 nnU-Net 2D 展示跨任务表现，用 SegFormer-B2 做 Transformer 对照，保留 U-Net 作为经典基线。U-Net++ 重点讲超声改进。</p>
<nav><a href="#version">版本编号</a><a href="#us">超声改进</a><a href="#detail">五指标明细</a><a href="versions.csv">配置与权重清单 CSV</a></nav></header>
<h2>01　四任务测试 Dice</h2>"""
doc += table(['模型','用途',*tasks,'等权平均'],overview,range(2,7))
doc += """<p>绿色为列内最高值。四个数据集分别训练权重，按未舍入的病例宏平均 Dice 等权汇总。用同一模型跨任务比较，不把各列最高分拼成一个模型的成绩。</p>
<aside><b>全组建议</b>　Otsu、自适应阈值、U-Net、nnU-Net 2D、SegFormer-B2、MedSAM 共六种方法。保留 A 和 C 的分工，满足至少五种基线与四类方法的要求。MedSAM 的自动提示、人工提示和 Oracle 结果分列。当前 Web 尚未注册 nnU-Net 2D 和 SegFormer-B2，FAZ 还需接入及联调。</aside>
<h2 id="version">02　建议采用的实验版本</h2>"""
doc += table(['模型',*tasks],[[m,*[f'{i:03d} · 第 {selected[i]["best_epoch"]} 轮' for i in ids]] for m,ids in versions.items()])
doc += """<p>编号省略 B-EXP- 前缀。nnU-Net 采用固定划分的 2D 方案，滑窗步长比例 0.5，关闭镜像增强。SegFormer-B2 使用官方 MiT-B2 预训练权重。FAZ 选 053，降低学习率并裁剪梯度，曾用同一测试集查看 052 的中断参考结果。其余模型按配置推理。</p>
<h2 id="us">03　超声答辩重点 · 降低误报的代价</h2>"""
us = []
for i,label in [(21,'U-Net++ 基线'),(30,'加深监督、分类辅助、阴性加权及困难负样本挖掘'),(32,'沿用 030 权重，调整阈值并过滤小面积预测'),(43,'SegFormer-B2 基线'),(45,'加分类辅助、阴性加权及困难负样本挖掘')]:
    s=load_json(idx[i]['summary_or_status'])
    a=s['all']
    us.append([f'{i:03d}',label,a['metrics']['dice']['patient_macro'],s['gt_positive']['metrics']['dice']['patient_macro'],a['n_negative_false_positives'],a['n_complete_misses']])
doc+=table(['编号','方案','整体 Dice','阳性 Dice','误报 / 488','阳性全空 / 325'],us)
doc+="""<p>032 由验证集选定。阴性权重 1.5，困难负样本损失系数 0.15，像素阈值 0.60，整图预测前景总面积小于 2048 像素时置空。045 用 0.50，不做面积过滤。二者均关闭推理时的分类判空。047 仅有验证集结果。阳性全空是零重叠的一部分。</p>
<h2 id="detail">04　测试集五指标明细</h2>"""
for j,t in enumerate(tasks):
    part = [selected[ids[j]] for ids in versions.values()]
    doc += f'<section><h3>{t}　<small>{part[0]["images"]} 张图 · {part[0]["patients"]} 位患者</small></h3>'
    doc += table(['模型','Dice ↑','IoU ↑','Precision ↑','Recall ↑','HD95 ↓ (px)','HD95 有效图','阳性 Dice ↑'],
        [[v['model'],*[v[k] for k in metrics],v['hd95_valid_images'],v['positive_dice']] for v in part])
    doc += '</section>'
doc += """<footer>按公共评价协议 1.3，先对患者内的有效图像平均，再对患者等权平均。双空 Dice 为 1，HD95 仅在标注和预测均非空时有效。训练预算存在差异，Duke DME 仅有两位测试患者。CSV 中的配置、权重和结果路径均相对于 backups/member-B-20261222-1326。</footer></html>"""
assert doc.count('<table>')==7 and 'swin' not in doc.lower()
with (out/'versions.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(selected[1]))
    w.writeheader()
    w.writerows(selected.values())
with (out/'selection.html').open('x',encoding='utf-8') as f:
    f.write(doc)
print([(m,round(rest[-1],4)) for m,*rest in overview],len(read_csv(out/'versions.csv')))
