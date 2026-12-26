# -*- coding: utf-8 -*-
"""生成 03-11 模型页 .slide 源文件（三种版式 T2/T3/T4）。"""
from pathlib import Path
from string import Template

HERE = Path(__file__).resolve().parent
SLIDES = HERE / "slides"

HEAD = """<Slide style={{ width: 1280, height: 720, background: '#FFFFFF', padding: '60px 60px 60px 60px', flexDirection: 'column', fontFamily: 'Arial', eaFontFamily: '腾讯体 W3', color: '#26282E' }}>
    <Box style={{ height: 82, flexDirection: 'column' }}>
        <Text style={{ marginTop: 8, fontFamily: '腾讯体 W7', fontSize: 32, fontWeight: 'bold', color: '#1A3358', lineHeight: 1.2 }}>$title</Text>
        <Box style={{ marginTop: 20, height: 1, background: '#D3DBE5' }} />
    </Box>
"""

FOOT = """
    <Box style={{ position: 'absolute', left: 60, right: 60, bottom: 24, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
        <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#6B7480', lineHeight: 1.4 }}>$src</Text>
        <Text style={{ fontFamily: 'Arial', fontSize: 14, color: '#6B7480', lineHeight: 1.4 }}>$page / 12</Text>
    </Box>
</Slide>
"""

T2 = Template(HEAD + """
    <Box style={{ marginTop: 22, height: 496, flexDirection: 'row', gap: 24 }}>
        <Box style={{ width: 660, height: 496, flexDirection: 'column', alignItems: 'center', gap: 10 }}>
            <Image src="assets/$img" style={{ width: 660, height: 367 }} />
            <Box style={{ width: 660, flexDirection: 'column' }}>
                <Text style={{ fontFamily: '腾讯体 W3', fontSize: 19, color: '#26282E', lineHeight: 1.5 }}><span style={{ fontFamily: '腾讯体 W7', fontWeight: 'bold', color: '#1A3358' }}>读图要点　</span>$b1</Text>
                <Text style={{ fontFamily: '腾讯体 W3', fontSize: 19, color: '#26282E', lineHeight: 1.5 }}>$b2</Text>
            </Box>
        </Box>
        <Box style={{ width: 476, height: 496, flexDirection: 'column', gap: 14 }}>
            <Box style={{ flexDirection: 'row', gap: 12 }}>
                <Box style={{ width: 232, height: 102, background: '#EAF0F6', borderRadius: 10, padding: '10px 14px', flexDirection: 'column' }}>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#4A73A8', lineHeight: 1.3 }}>$l1</Text>
                    <Text style={{ fontFamily: 'Arial', fontSize: 34, fontWeight: 'bold', color: '#1A3358', lineHeight: 1.15 }}>$v1</Text>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#5B6470', lineHeight: 1.3 }}>$n1</Text>
                </Box>
                <Box style={{ width: 232, height: 102, background: '#EAF0F6', borderRadius: 10, padding: '10px 14px', flexDirection: 'column' }}>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#4A73A8', lineHeight: 1.3 }}>$l2</Text>
                    <Text style={{ fontFamily: 'Arial', fontSize: 34, fontWeight: 'bold', color: '#1A3358', lineHeight: 1.15 }}>$v2</Text>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#5B6470', lineHeight: 1.3 }}>$n2</Text>
                </Box>
            </Box>
            <Box style={{ flexDirection: 'row', gap: 12 }}>
                <Box style={{ width: 232, height: 102, background: '#EAF0F6', borderRadius: 10, padding: '10px 14px', flexDirection: 'column' }}>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#4A73A8', lineHeight: 1.3 }}>$l3</Text>
                    <Text style={{ fontFamily: 'Arial', fontSize: 34, fontWeight: 'bold', color: '#1A3358', lineHeight: 1.15 }}>$v3</Text>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#5B6470', lineHeight: 1.3 }}>$n3</Text>
                </Box>
                <Box style={{ width: 232, height: 102, background: '#EAF0F6', borderRadius: 10, padding: '10px 14px', flexDirection: 'column' }}>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#4A73A8', lineHeight: 1.3 }}>$l4</Text>
                    <Text style={{ fontFamily: 'Arial', fontSize: 34, fontWeight: 'bold', color: '#1A3358', lineHeight: 1.15 }}>$v4</Text>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#5B6470', lineHeight: 1.3 }}>$n4</Text>
                </Box>
            </Box>
            <Box style={{ height: 266, background: '#1A3358', borderRadius: 10, padding: '14px 16px', flexDirection: 'column', gap: 6 }}>
                <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#82A1C4', lineHeight: 1.3 }}>所以呢</Text>
                <Text style={{ fontFamily: '腾讯体 W3', fontSize: 19, color: '#FFFFFF', lineHeight: 1.5 }}>$so</Text>
            </Box>
        </Box>
    </Box>
""" + FOOT)

T3 = Template(HEAD + """
    <Box style={{ marginTop: 22, height: 496, flexDirection: 'column', gap: 12 }}>
        <Box style={{ height: 80, flexDirection: 'row', gap: 20 }}>
            <Box style={{ width: 275, height: 80, background: '#EAF0F6', borderRadius: 8, padding: '0 14px', flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
                <Box style={{ flexDirection: 'column', gap: 2 }}>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#4A73A8', lineHeight: 1.3 }}>$l1</Text>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#5B6470', lineHeight: 1.3 }}>$n1</Text>
                </Box>
                <Text style={{ fontFamily: 'Arial', fontSize: 32, fontWeight: 'bold', color: '#1A3358', lineHeight: 1.1 }}>$v1</Text>
            </Box>
            <Box style={{ width: 275, height: 80, background: '#EAF0F6', borderRadius: 8, padding: '0 14px', flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
                <Box style={{ flexDirection: 'column', gap: 2 }}>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#4A73A8', lineHeight: 1.3 }}>$l2</Text>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#5B6470', lineHeight: 1.3 }}>$n2</Text>
                </Box>
                <Text style={{ fontFamily: 'Arial', fontSize: 32, fontWeight: 'bold', color: '#1A3358', lineHeight: 1.1 }}>$v2</Text>
            </Box>
            <Box style={{ width: 275, height: 80, background: '#EAF0F6', borderRadius: 8, padding: '0 14px', flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
                <Box style={{ flexDirection: 'column', gap: 2 }}>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#4A73A8', lineHeight: 1.3 }}>$l3</Text>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#5B6470', lineHeight: 1.3 }}>$n3</Text>
                </Box>
                <Text style={{ fontFamily: 'Arial', fontSize: 32, fontWeight: 'bold', color: '#1A3358', lineHeight: 1.1 }}>$v3</Text>
            </Box>
            <Box style={{ width: 275, height: 80, background: '#234B80', borderRadius: 8, padding: '0 14px', flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}>
                <Box style={{ flexDirection: 'column', gap: 2 }}>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#C9D6E4', lineHeight: 1.3 }}>$l4</Text>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 14, color: '#C9D6E4', lineHeight: 1.3 }}>$n4</Text>
                </Box>
                <Text style={{ fontFamily: 'Arial', fontSize: 32, fontWeight: 'bold', color: '#FFFFFF', lineHeight: 1.1 }}>$v4</Text>
            </Box>
        </Box>
        <Box style={{ width: 1160, height: 341, justifyContent: 'center', alignItems: 'center' }}>
            <Image src="assets/$img" style={{ width: 1150, height: 341 }} />
        </Box>
        <Box style={{ height: 51, background: '#EAF0F6', borderRadius: 8, padding: '0 16px', justifyContent: 'center' }}>
            <Text style={{ fontFamily: '腾讯体 W3', fontSize: 19, color: '#26282E', lineHeight: 1.4 }}><span style={{ fontFamily: '腾讯体 W7', fontWeight: 'bold', color: '#1A3358' }}>所以呢　</span>$so</Text>
        </Box>
    </Box>
""" + FOOT)

T4 = Template(HEAD + """
    <Box style={{ marginTop: 22, height: 496, flexDirection: 'row', gap: 24 }}>
        <Box style={{ width: 300, height: 496, background: '#1A3358', borderRadius: 12, padding: '24px 22px', flexDirection: 'column', justifyContent: 'space-between' }}>
            <Box style={{ flexDirection: 'column', gap: 6 }}>
                <Text style={{ fontFamily: '腾讯体 W3', fontSize: 15, color: '#82A1C4', letterSpacing: 1, lineHeight: 1.3 }}>$tag</Text>
                <Text style={{ fontFamily: '腾讯体 W7', fontSize: 21, fontWeight: 'bold', color: '#FFFFFF', lineHeight: 1.35 }}>$name</Text>
            </Box>
            <Box style={{ flexDirection: 'column', gap: 18 }}>
                <Box style={{ flexDirection: 'column', gap: 2 }}>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 15, color: '#C9D6E4', lineHeight: 1.3 }}>$l1</Text>
                    <Text style={{ fontFamily: 'Arial', fontSize: 44, fontWeight: 'bold', color: '#FFFFFF', lineHeight: 1.1 }}>$v1</Text>
                </Box>
                <Box style={{ flexDirection: 'column', gap: 2 }}>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 15, color: '#C9D6E4', lineHeight: 1.3 }}>$l2</Text>
                    <Text style={{ fontFamily: 'Arial', fontSize: 44, fontWeight: 'bold', color: '#FFFFFF', lineHeight: 1.1 }}>$v2</Text>
                </Box>
                <Box style={{ flexDirection: 'column', gap: 2 }}>
                    <Text style={{ fontFamily: '腾讯体 W3', fontSize: 15, color: '#C9D6E4', lineHeight: 1.3 }}>$l3</Text>
                    <Text style={{ fontFamily: 'Arial', fontSize: 44, fontWeight: 'bold', color: '#FFFFFF', lineHeight: 1.1 }}>$v3</Text>
                </Box>
            </Box>
            <Text style={{ fontFamily: '腾讯体 W3', fontSize: 19, color: '#FFFFFF', lineHeight: 1.55 }}><span style={{ fontFamily: '腾讯体 W7', fontWeight: 'bold', color: '#82A1C4' }}>所以呢　</span>$so</Text>
        </Box>
        <Box style={{ width: 836, height: 496, justifyContent: 'center', alignItems: 'center' }}>
            <Image src="assets/$img" style={{ width: 836, height: 464 }} />
        </Box>
    </Box>
""" + FOOT)

BASE_SRC = "测试集 180 张 / 429 框 · L320（352 输入）· NMS IoU 0.60 · multi_label=1 · P/R 取 conf 0.13 · 数据：sweep_test"
DEP_SRC = "测试集 180 张 / 429 框 · L320（352 输入）· NMS IoU 0.60 · multi_label=1 · 阈值：龟裂 0.08 / 其余 0.13 · 数据：ensemble_test_x416cr"

PAGES = []

# 03 e40  T2
PAGES.append(("03", T2, dict(
    page="03", title="e40 基线：mAP50 70.41，龟裂召回仅 24.6% 拉低整体",
    img="e40_std.png",
    l1="mAP50", v1="70.41", n1="九组中最低",
    l2="mAP50-95", v2="37.03", n2="框质量偏弱",
    l3="龟裂召回 R", v3="24.6%", n3="龟裂 AP50 40.1",
    l4="整体精确率 P", v4="72.3%", n4="召回 R 62.9%",
    b1="划痕 AP50 89.4、斑块 87.9 是两处高地；麻点召回只有 57.8%。",
    b2="轧入氧化皮 AP50 47.3，仅高于龟裂，是第二大洼地。",
    so="e40 是后续所有对比的基准线：mAP50 70.41、龟裂召回 24.6%；之后任何微调至少要在 mAP50 上抬 1 个点才算有效。",
    src=BASE_SRC)))

# 04 ft1  T3
PAGES.append(("04", T3, dict(
    page="04", title="ft1 过采样龟裂：龟裂召回 +11.6 个点，整体精确率被拉低 6.1",
    img="ft1_wide.png",
    l1="mAP50", v1="71.54", n1="较 e40 +1.13",
    l2="mAP50-95", v2="36.82", n2="较 e40 −0.21",
    l3="龟裂召回 R", v3="36.2%", n3="较 e40 +11.6",
    l4="整体精确率 P", v4="66.2%", n4="较 e40 −6.1",
    so="过采样把龟裂召回从 24.6% 拉到 36.2%，代价是精确率跌 6.1 个点：只靠堆正样本换得到召回，换不到框质量。",
    src=BASE_SRC)))

# 05 v2  T4
PAGES.append(("05", T4, dict(
    page="05", title="v2 低 lr 微调：mAP50 72.41，四组基线里指标最均衡",
    img="v2_big.png", tag="基线微调 · 4 组基线之一", name="v2 低 lr 微调",
    l1="mAP50", v1="72.41", l2="mAP50-95", v2="37.83", l3="龟裂召回 R", v3="45.4%",
    so="低 lr 已把精度收住；继续压 lr 提不动分，要换分辨率或换策略。",
    src=BASE_SRC)))

# 06 mosaic02  T2
PAGES.append(("06", T2, dict(
    page="06", title="mosaic02：龟裂 AP50 45.3 四组基线最高，召回却退回 36.3%",
    img="mosaic02_std.png",
    l1="mAP50", v1="72.77", n1="四组基线最高",
    l2="mAP50-95", v2="37.81", n2="与 v2 持平",
    l3="龟裂 AP50", v3="45.3%", n3="四组基线最高",
    l4="龟裂召回 R", v4="36.3%", n4="框更准、漏检多",
    b1="龟裂 AP50 是四组基线最高，但召回只有 36.3%：准星上去了，覆盖面没上去。",
    b2="划痕 P 79.0 / R 94.0 双高；夹杂物 AP50 78.3 是唯一回落项。",
    so="低 Mosaic 只把龟裂 AP50 抬高 1.4 个点、AP50-95 与 v2 持平；它的增益随后被 416 微调（mAP50 73.45）整体覆盖。",
    src=BASE_SRC)))

# 07 x416  T3
PAGES.append(("07", T3, dict(
    page="07", title="x416 单模型部署：mAP50 73.45，按类阈值把龟裂召回拉到 71.0%",
    img="x416_wide.png",
    l1="mAP50", v1="73.45", n1="较 mosaic02 +0.68",
    l2="mAP50-95", v2="39.39", n2="较 mosaic02 +1.58",
    l3="龟裂召回 R", v3="71.0%", n3="部署阈值 0.08",
    l4="部署精确率 P", v4="54.8%", n4="召回 R 76.5%",
    so="单次前向的最优配置就是 x416 单模型；54.8% 的精确率意味着误检偏多，这是拿精度换龟裂召回的明确取舍。",
    src=DEP_SRC)))

# 08 x416cr  T4
PAGES.append(("08", T4, dict(
    page="08", title="x416cr 单模型：整体召回 80.2% 最高，但龟裂 AP50 反降到 37.8",
    img="x416cr_big.png", tag="龟裂×2 微调 · 单模型", name="x416_ft_crazing",
    l1="整体召回 R", v1="80.2%", l2="龟裂 AP50", v2="37.8", l3="mAP50", v3="73.28",
    so="召回九组最高、龟裂框最粗；单模型不占优，融合时用来补另一路召回。",
    src=DEP_SRC)))

# 09 方案B  T2
PAGES.append(("09", T2, dict(
    page="09", title="方案B：翻转 TTA + WBF 把 mAP50 提到 75.92，龟裂 AP50 44.3",
    img="b_x416_flip_std.png",
    l1="mAP50", v1="75.92", n1="较 x416 +2.47",
    l2="mAP50-95", v2="40.35", n2="较 x416 +0.96",
    l3="龟裂 AP50", v3="44.3%", n3="较 x416 +0.7",
    l4="部署精确率 P", v4="58.3%", n4="召回 R 76.9%",
    b1="相比 x416：精确率 54.8→58.3、召回 76.5→76.9，精度召回同时抬升。",
    b2="轧入氧化皮 AP50 57.3→63.8；麻点 80.6→79.0，WBF 对密集小框略损。",
    so="不想维护两个模型时，方案B 是单模型之外最便宜的增益：多 1 次前向换 mAP50 +2.47、P +3.5。",
    src=DEP_SRC)))

# 10 x416cr_flip  T3
PAGES.append(("10", T3, dict(
    page="10", title="x416cr 做 TTA：mAP50 76.46 九组最高，龟裂 AP50 51.1 也是最高",
    img="x416cr_flip_wide.png",
    l1="mAP50", v1="76.46", n1="九组最高",
    l2="mAP50-95", v2="40.74", n2="次于融合 40.84",
    l3="龟裂 AP50", v3="51.1%", n3="较单模型 +13.3",
    l4="整体召回 R", v4="80.4%", n4="部署阈值下 P 58.7%",
    so="只选一个 2 次前向配置时，x416cr+翻转TTA 的 mAP50 最高；它把龟裂 AP50 从 37.8 拉到 51.1，是龟裂单项最优。",
    src=DEP_SRC)))

# 11 fusion  T4
PAGES.append(("11", T4, dict(
    page="11", title="双模型融合：mAP50 76.34、mAP50-95 40.84 双最高，精度优先推荐",
    img="fusion_dual_big.png", tag="推荐配置 · 4 次前向", name="双模型融合",
    l1="mAP50", v1="76.34", l2="mAP50-95", v2="40.84", l3="部署精确率 P", v3="59.2%",
    so="精度优先选它；只够 1 次前向时退回 x416 单模型。",
    src=DEP_SRC)))

for name, tpl, kw in PAGES:
    out = SLIDES / ("%s.slide" % name)
    out.write_text(tpl.substitute(**kw), encoding="utf-8")
    print("written", out.name)
