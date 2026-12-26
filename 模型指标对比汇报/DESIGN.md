# DESIGN.md — 模型指标对比汇报

## 全局约定
- 画布 1280×720，padding 60；标题区 y60–140（标题 32px + 1px 贯通细线），正文区 y164–660，页脚 y≈676。
- 色板：深海商务蓝 —— 底色 #FFFFFF，正文 #26282E，主色 #234B80，辅色 #4A73A8，强调 #1A3358，浅色 #82A1C4，分隔 #D3DBE5；浅底 #EAF0F6（主色 8%）。
- 字体：中文标题 腾讯体 W7，正文 腾讯体 W3；数字/英文 Arial。字号：页标题 32，小标题 24/21，正文 19，KPI 数字 44（Arial），脚注 14。
- 视觉母题：页标题下 1px 贯通细线；页脚左来源口径、右页码。
- 折线图（图片素材）：四条线 = 精确率 P（蓝 #1f77b4）、召回率 R（橙 #ff7f0e）、AP50（绿 #2ca02c）、AP50-95（红 #d62728）；横轴六类缺陷。

## 页面规划

| 页 | 类型 | 版式 | 标题（判断句） | 主视觉 | 说明 |
|---|---|---|---|---|---|
| 01 | cover | hero | NEU-X811 表面缺陷检测 九组推理配置测试集对比 | 右侧深蓝色块 | 六类缺陷 P/R/AP50/AP50-95 折线图汇编；日期 2026-12-26 |
| 02 | content | T1 总览拼图 + 左栏 KPI | 双模型融合把测试集 mAP50 推到 76.34，龟裂仍是全系短板 | overview_grid.png 700×480 | 左侧 2×2 KPI + 解读卡；拼图九宫格总览 |
| 03 | content | T2 左图右解 | e40 基线：mAP50 70.41，龟裂召回仅 24.6% 拉低整体 | e40_std.png 720×400 | 右侧 2×2 KPI + 解读卡 + 底部结论条 |
| 04 | content | T3 顶 KPI 行 + 宽图 | ft1 过采样龟裂：龟裂召回 +11.6 个点，整体精确率被拉低 6.1 | ft1_wide.png 1160×344 | 顶部 4 个 KPI 卡 + 结论条 |
| 05 | content | T4 深色侧栏 + 大图 | v2 低 lr 微调：mAP50 72.41，四组基线里指标最均衡 | v2_big.png 836×464 | 左侧 300px 深蓝 KPI 栏（白字）+ 右侧大图 |
| 06 | content | T2 | mosaic02：龟裂 AP50 45.3 四组基线最高，召回却退回 36.3% | mosaic02_std.png | 同 T2 |
| 07 | content | T3 | x416 单模型部署：mAP50 73.45，按类阈值把龟裂召回拉到 71.0% | x416_wide.png | 同 T3 |
| 08 | content | T4 | x416cr 单模型：整体召回 80.2% 最高，但龟裂 AP50 反降到 37.8 | x416cr_big.png | 同 T4 |
| 09 | content | T2 | 方案B：翻转 TTA + WBF 把 mAP50 提到 75.92，龟裂 AP50 44.3 | b_x416_flip_std.png | 同 T2 |
| 10 | content | T3 | x416cr 做 TTA：mAP50 76.46，龟裂 AP50 51.1 为九组最高 | x416cr_flip_wide.png | 同 T3 |
| 11 | content | T4 | 双模型融合：mAP50 76.34、mAP50-95 40.84 双最高，精度优先推荐 | fusion_dual_big.png | 同 T4 |
| 12 | content | T5 原生条形图 + 结论卡 | 结论：精度优先用双模型融合，单次前向退回 x416，下一步补龟裂框质量 | 原生 Chart barChart 9 配置 mAP50/mAP50-95 | 左侧 3 条结论卡 + 底部结论条 |

## 配图清单
| 文件 | 用途 | 来源 | 使用页 |
|---|---|---|---|
| assets/overview_grid.png | 九宫格总览拼图 | project_scripts/plot_model_metrics.py 生成 | 02 |
| assets/*_std/_wide/_big.png | 9 个配置纯折线图三种尺寸 | project_scripts/plot_model_metrics_ppt.py（matplotlib 由测试集结果 CSV/JSON 生成） | 03–11 |
