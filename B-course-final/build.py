"""Rebuild the offline report from the adjacent versions.csv. The ablation table is frozen."""
import csv
from pathlib import Path
from statistics import mean
out=Path(__file__).resolve().parent
with (out/'versions.csv').open(encoding='utf-8-sig',newline='') as f:
    records=list(csv.DictReader(f))
tasks=['CHASE_DB1','Duke DME','Ultrasound','OCTA-500 3M FAZ']
versions={'nnU-Net 2D':[15,16,17,55],'SegFormer-B2':[41,42,45,57],'U-Net':[1,2,3,54],'U-Net++':[19,20,32,56]}
metrics=['dice','iou','precision','recall','hd95']
selected={int(r['experiment'][-3:]):r for r in records}
assert len(records)==len(selected)==16
overview=[]
for model,ids in versions.items():
    for dataset,i in zip(tasks,ids):
        r=selected[i]
        assert r['model']==model and r['dataset']==dataset
        for key in metrics+['positive_dice']: r[key]=float(r[key])
    scores=[selected[i]['dice'] for i in ids]
    overview.append([model,selected[ids[0]]['role'],*scores,mean(scores)])
assert sum(int(r['images']) for r in records)==3572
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
<aside><b>全组建议</b>　Otsu、自适应阈值、U-Net、nnU-Net 2D、SegFormer-B2、MedSAM 共六种方法。保留 A 和 C 的分工，满足至少五种基线与四类方法的要求。MedSAM 的自动提示、人工提示和 Oracle 结果分列。Web 端接入请使用 B-handoff 中的版本清单与三通道读取接口。</aside>
<h2 id="version">02　建议采用的实验版本</h2>"""
doc += table(['模型',*tasks],[[m,*[f'{i:03d} · 第 {selected[i]["best_epoch"]} 轮' for i in ids]] for m,ids in versions.items()])
doc += """<p>编号省略 B-EXP- 前缀。nnU-Net 采用固定划分的 2D 方案，滑窗步长比例 0.5，关闭镜像增强。SegFormer-B2 使用官方 MiT-B2 预训练权重。FAZ 采用论文划分 140 / 10 / 50，使用 OPL_BM、ILM_OPL、FULL 三通道，四模型各训练 60 轮，阈值 0.5。057 延用降低学习率与裁剪梯度的设置。旧实验使用不同划分及输入，不能单独归因于输入变化。其余模型按配置推理。</p>
<h2 id="us">03　超声答辩重点 · 降低误报的代价</h2>"""
doc+='<div class="wide"><table><thead><tr><th>编号</th><th>方案</th><th>整体 Dice</th><th>阳性 Dice</th><th>误报 / 488</th><th>阳性全空 / 325</th></tr></thead><tbody><tr><td>021</td><td>U-Net++ 基线</td><td>0.2718</td><td>0.5625</td><td>475</td><td>0</td></tr><tr><td>030</td><td>加深监督、分类辅助、阴性加权及困难负样本挖掘</td><td>0.3506</td><td>0.5403</td><td>407</td><td>4</td></tr><tr><td>032</td><td>沿用 030 权重，调整阈值并过滤小面积预测</td><td>0.4623</td><td>0.5248</td><td>309</td><td>20</td></tr><tr><td>043</td><td>SegFormer-B2 基线</td><td>0.3062</td><td>0.5523</td><td>444</td><td>1</td></tr><tr><td>045</td><td>加分类辅助、阴性加权及困难负样本挖掘</td><td>0.3847</td><td>0.5699</td><td>390</td><td>6</td></tr></tbody></table></div><p>032 由验证集选定。阴性权重 1.5，困难负样本损失系数 0.15，像素阈值 0.60，整图预测前景总面积小于 2048 像素时置空。045 用 0.50，不做面积过滤。二者均关闭推理时的分类判空。047 仅有验证集结果。阳性全空是零重叠的一部分。</p>\n<h2 id="detail">04\u3000测试集五指标明细</h2>'
for j,t in enumerate(tasks):
    part = [selected[ids[j]] for ids in versions.values()]
    doc += f'<section><h3>{t}　<small>{part[0]["images"]} 张图 · {part[0]["patients"]} 位患者</small></h3>'
    doc += table(['模型','Dice ↑','IoU ↑','Precision ↑','Recall ↑','HD95 ↓ (px)','HD95 有效图','阳性 Dice ↑'],
        [[v['model'],*[v[k] for k in metrics],v['hd95_valid_images'],v['positive_dice']] for v in part])
    doc += '</section>'
doc += """<footer>按公共评价协议 1.3，先对患者内的有效图像平均，再对患者等权平均。双空 Dice 为 1，HD95 仅在标注和预测均非空时有效。训练预算存在差异，Duke DME 仅有两位测试患者。CSV 中的配置、权重和结果路径均相对于配套的 B-handoff 目录。</footer></html>"""
assert doc.count('<table>')==7 and 'swin' not in doc.lower()

target=out/'selection.html'
if not target.exists():
    with target.open('x',encoding='utf-8',newline='') as f:f.write(doc)
elif target.read_text(encoding='utf-8')!=doc:
    raise FileExistsError('Build in a new folder to preserve the previous report')
print([(r[0],round(r[-1],4)) for r in overview])
