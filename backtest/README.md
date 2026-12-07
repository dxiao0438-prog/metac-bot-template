# P-007 春季回测框架（P5，无泄漏）

总经理已批“P5 回测先行”。本框架在春季开赛前，用已裁决题比较候选配置
（1×1 vs 1×3、截断 vs 不截断、mean vs median），选中配置再进正式轮次。
全部离线跑、$0、不调真实 LLM、不登录、不提交、不碰 fork。

## 布局

| 文件 | 作用 |
|---|---|
| `backtest.py` | 回测 harness（stdlib only）：泄漏门、研究、预测、聚合、打分、bootstrap、账本；`--backend mock\|gemini`（默认 mock） |
| `gemini_backend.py` | 真实 Gemini 后端：stdlib urllib 调 `gemini-3.5-flash-lite`，key 只读环境变量，5 秒 pacing（≤12 RPM），429/5xx 最多重试 3 次 |
| `peer_fetch.py` | peer 快照拉取（只读 GET）：bulk-forecast-read + `with_cp=true` posts feed，提预测时点 CP；history 缺失即记 n/a，绝不用当前 CP 冒充 |
| `validate_backtest.yml` | GHA workflow 草稿（提交进 fork 用）：先拉 peer 快照，再跑真实后端 6 配置 x 3 题，summary 当 artifact 上传；只 workflow_dispatch |
| `peer_assessment_2026-12-07.md` | peer 路线评估：bot 已预测 10 题全部 open，0 道已裁决——当前无可用数据，最早 2027-01-01 |
| `questions/` | 3 道真实已裁决题 + 1 道合成 peer 演示题（见下） |
| `configs/` | 6 个候选配置 A–F（见下） |
| `tests/test_backtest.py` | 31 个单元测试（stdlib unittest，无网络） |
| `tests/test_gemini_backend.py` | 9 个单元测试（本地 stub HTTP 服务器，不调真实 Google、不需要真 key） |
| `tests/test_peer_fetch.py` | 13 个单元测试（canned API payload，不联网、不需要 token） |
| `tests/test_p7.py` | 27 个单元测试（P7 四级阶梯：L1 小数/裸数字/总和规则、L2 字母/名字变体、L3 带报错重问、L4 均匀保底 + 证据排除、46770 端到端） |
| `run_validation.sh` | 一键验证：测试 + 主验证跑 + peer 演示跑 |
| `runs/`、`runs_peer_demo/` | 运行记录：每配置 era 目录 + append-only `ledger.jsonl` + `summary_*.md` |
| `main_reference.py` | fork main.py 的只读副本（结构参照，不改） |

## 怎么跑

```bash
cd workspace/goals/goal-2/hidden_files/p007-backtest
bash run_validation.sh            # 一键：测试 + 6 配置 x 3 题 + peer 演示
python3 -m unittest discover -s tests -v   # 只跑测试（84 个）
python3 backtest.py --questions questions/post_46429.json questions/post_46770.json questions/post_46466.json --configs-dir configs --out runs
python3 backtest.py --questions questions/post_46429.json --config configs/b_1x3_mean_clip01.json --dry-run   # 干跑：只算分，不写账本
```

## 真实模型跑（总经理 2026-12-07 04:51 已批准，只用免费额度）

```bash
GEMINI_API_KEY=$GEMINI_API_KEY python3 backtest.py --backend gemini \
  --questions questions/post_46429.json questions/post_46770.json questions/post_46466.json \
  --configs-dir configs --out runs_gemini
```

- 成本：6 配置 x 3 题 = 最多 48 次调用（A 每题 1 次，其余每题 3 次），
  后端 5 秒 pacing（≤12 RPM，免费档 15 RPM/500 RPD 内），约 4–6 分钟；
  不花钱、不绑卡、不换模型。key 只从环境变量读，文件里没有任何 key 值。
- 没 key 时 `--backend gemini` 立即报错，不跑、不问你要 key。
- 每次调用失败（429 耗尽重试 / 400 / 空文本）只让当题变 fallback，
  不中断整轮；fallback 数会写进 summary。
- 线上跑走 GHA：见 `validate_backtest.yml`（先提交进 fork，见文件头
  的提交说明；只 workflow_dispatch 手动触发，跑完 summary 当 artifact）。

## P7 多选解析稳健性（2026-12-07，run #2 的教训）

run #2 里 post 46770（多选）六配置全 fallback：lite parser LLM 常抄
百分数（45 而不是 0.45）、各选项总和 ≠1、字母代号 Option_A 映射失败，
而库内重试是同一 prompt 原样重试 3 次、无报错反馈。修复是四级阶梯，
只在 harness 内实现（`backtest.py`，不动 fork、不动 bot 逻辑）：

- **L1 主解析**：接受 `名字: 45%` / `名字: 0.45` / `名字: 45`（裸数字
  >1 按百分数读），并执行生产解析器的校验（每项 ∈ [0,1]、总和 ∈
  [0.99, 1.01]）；forecaster 提示词补一句“概率一律写 0–1 小数，不要写
  百分数；各选项总和须为 1”。
- **L2 正则兜底**：主解析失败后，对推理原文跑确定性正则提取
  （`extract_option_list_with_percentage_afterwards`，镜像库内同名函数
  的变体族：Option_A / Option A / (A) / 裸字母、Option "名" / "名" /
  Option 名 / 裸名、分隔符 :/-/、值 %/小数/裸数字；总和 ∈ [0.99, 1.02]，
  归一化后返回）。不花第二次 LLM 调用。
- **L3 带报错重问**：正则也失败 → 只重问 forecaster 一次，prompt 只给
  格式（`<真实选项名>: <0–100 的数字>`，逐行、别无他文），并把上次具体
  报错写进 prompt。重问结果再过 L1、L2。
- **L4 均匀保底**：仍失败 → 均匀分布（每项 1/N）并记账标记 fallback，
  不跳题。L4 的预测会打分，但**不进排名证据**（排名均值与配对 bootstrap
  只用非 fallback 的 scored 结果）；fallback 率与 P7 救回数是 summary
  里的单独列；每题记 `p7_level`（1 干净 / 2 正则救回 / 3 重问救回 /
  4 均匀保底）与 `parse_levels`（每成员一级）。

验证（2026-12-07）：84 个单元测试全过；mock 验证跑 6 配置 x 3 题
18 个分数与 215212Z 基线逐字相同（46770 各配置 -0.2797 / -0.3565 /
-0.3852 / -0.4071 / -0.3725 / -0.3193，mock 从不触发阶梯，prompt 改动
不影响 mock 输出）；run #2 形状的字母行输出（`Option_A: 45` 等）
在 L2 被救回，打分 ln(0.45)。真实后端实测未做：本机 shell 环境里
`GEMINI_API_KEY` 未设置（后端按设计干净拒绝，未联网、未找 key），
真实模型上的救回率待 GHA workflow 实跑（用 fork 已存 secret）验证，
验证目标：fallback 率 6/6 → 0/6，每级阶梯命中次数记账。

## peer 分数据：当前无可用数据（2026-12-07 已评估）

详见 `peer_assessment_2026-12-07.md`。一句话：bot 已预测的 10 道题
全部仍 open（0 道已裁决），测试区已裁决的 3 道 bot 从未预测过且早于
lite 发布（不可回测）。peer 拉取脚本 `peer_fetch.py` 与 workflow 步骤
已建好待命，最早 2027-01-01（Q43325、Q43322、Q43329 裁决）才有第一批
真实 peer 数据；春季赛季题在赛季内陆续裁决才是主量来源。
技术限制：公开拉取的聚合里 `history` 为 null、只有 `latest`（当前 CP），
`latest` 绝不能冒充预测时点 CP；带 token 的调用是否返回 history，须等
workflow 实跑才知道——若仍无，则 peer 只能等平台 `score_data` 或改走
benchmarking tier（后者须总经理再定夺，不擅自申请）。

## 候选配置（P5 要求比较的三组对照）

| 配置 | 含义 | 对应提案 |
|---|---|---|
| A 1x1 mean clip01 | 现行基线：1 报告 x 1 预测，mean 聚合，截断底 1% | fork 现状 |
| B 1x3 mean clip01 | 1 报告 x 3 预测，mean，1% | P1 |
| C 1x3 median clip01 | 1x3，median，1% | P1 + 聚合对照 |
| D 1x3 mean noclip | 1x3，mean，不截断（底 0） | P3“什么都不做”对照 |
| E 1x3 mean clip03 | 1x3，mean，截断底 3% | P3（只有回测胜出才采用） |
| F 1x3 mean clip01 P1b | B + 第 3 路读原始证据（不读摘要，防锚定） | P1b |

## 无泄漏是怎么保证的

- **预测时点 = 题目开放时点**（`forecast_time=open_time`，配置可改
  `spot_scoring`）。每条证据、每条教训必须有日期且 ≤ 预测时点；
  截止日之后的、没日期的，一律排除并计数（`evidence_after_cutoff`、
  `evidence_undated`、`lessons_after_cutoff`、`lessons_undated`），
  文本不进运行报告。Harness 没有任何实时读取路径，`realtime_reads`
  结构上恒为 0。
- **模型日期规则**：只在模型发布（默认 gemini-3.5-flash-lite，
  2026-07-01）之后才开放的题上打分；更早的题报“尚不可回测”，不强行打分。
- **截断只加在聚合后发布值上**，成员值原样保留在运行记录里（成员级
  截断会抹掉原始值，事后算不出放宽能得多少分——已用测试锁定）。
- **时代分桶**：配置一变即新 era（配置 JSON 的 sha256 前 8 位）；
  结果按 era 存目录，跨 era 比较用互不重叠的切片。
- **改判复核**：`fetch_fixtures.py --check-reresolution` 重拉已裁决题，
  比对 `resolution_set_time`；变了即标记“平台改判”，重打分（API 从不
  返回裁决值本身，时间戳移动是唯一公开信号）。
- **账本只追加**：`runs/ledger.jsonl` 每轮追加一行，不改写历史。

## 打分（spot peer）

`peer = 100 * (log_score(预测) - log_score(开放时点的社区预测))`。
二元/多选：log score = ln(裁决选项的概率)；数值/日期/离散：
log score = ln(裁决值处的密度)。数值 CDF 由申报的 6 个百分位
（10/20/40/60/80/90）分段线性构成，再与 3 倍宽尾部按 75/25 混合，
在题目的 200 桶 `continuous_range` 上求密度、归一化。
Brier 分数（二元/多选）作辅助。排名看平均 log score，并用配对
bootstrap（2000 次重抽）对照领先者。

## 验证跑的结果（2026-12-07，`runs/summary_20261206T191437Z.md`）

三道真实已裁决题（Fall 2026，全部 2026-11 开放、2026-12-01 裁决）：

| post | 类型 | 题目 | 裁决（公开页核实） |
|---|---|---|---|
| 46429 | binary | 美伊 12 月前是否重开战 | No |
| 46770 | multiple_choice | 第 120 届国会参议院民主党领袖 | Chuck Schumer |
| 46466 | numeric | PNC 2026 圣诞价格指数 | $52,983.24 |

- 6 配置 x 3 题 = 18 次打分，**全部 scored，0 fallback**；泄漏审计
  全部为 0（截止日后证据 0、未 dated 证据 0、截止日后教训 0、实时读取 0）。
- 各题 log score 均在合理范围：二元约 -0.13 ~ -0.18（锚 12% Yes，裁决 No）；
  多选约 -0.28 ~ -0.41（锚 Schumer 70%）；数值约 -8.24 ~ -8.58
  （密度单位是每美元，绝对值大是连续 log score 的量纲特性，不是失误）。
- 名义排名：B（1x3 mean clip01）-2.9126 领先，A（1x1）-2.9591；
  其余 -3.01 ~ -3.03。bootstrap 95% CI 基本都跨 0。
- peer 演示（合成题，社区 0.62、裁决 Yes）：log_score -0.3336，
  **peer = +14.44**（手算复核：100*(ln0.716 - ln0.62) = 14.44，一致）。
- 确定性：同一命令两次干跑，18 个分数逐字相同。
- 84 个单元测试全部通过（含泄漏门、截断只截聚合值、peer 手算值、
  改判 diff、mock 确定性、解析失败变 fallback、P7 四级阶梯与 46770
  端到端）。

## 这次验证证明了什么、没证明什么

**证明了：** 框架全流程跑通（拉取 fixture → 泄漏门 → 研究 → 预测 →
聚合 → 打分 → bootstrap → 账本），离线、可复现、$0；泄漏门确实会
拦截止日后/无日期的证据与教训；截断确实只动聚合值；peer 公式与
手算一致；数值 CDF 标准化（单调、归一）成立。

**没证明（不要拿这次跑的结果选配置）：**
1. **n=3 太小**，且预测来自确定性 mock（锚 + 哈希抖动），不是真实
   模型——名义排名 B 领先没有任何统计意义，CI 也基本跨 0。选配置
   至少要几十道题 + 真实 LLM 才能看。
2. **真实题的 peer score 算不出来**：公开 API 对已裁决题返回空聚合
   （history null、latest {}），拿不到开放时点的社区预测；验证跑的
   peer 一律记 n/a，只用 log score 排名。log score 跨题型平均会被数值
   题主导（密度量纲），混合题型比较时应按题型分开看或等社区快照
   到位后用 peer（无量纲）排名。
3. **没验证的路径**：真实 LLM 后端（mock 之外的 `LlmBackend` 实现）、
   date/discrete 真题（只有合成测试覆盖）、条件题（明确不支持，
   与 bot 的条件分支需要子题预测与既往预测有关）。
4. 数值 CDF 是 harness 自行实现的 75/25 三倍宽尾部混合；与 Metaculus
   服务端密度的边角处理可能不同，数值 log score 的绝对值是 harness
   分数，不是官方分数——但同一套打分器对所有配置一致，配置比较不受影响。

## 还缺什么（需定夺，不擅自做）

1. **真实 LLM 验证**：后端已建好（`gemini_backend.py`，84 个测试全过，
   mock 跑分数与此前验证逐字相同）。Harness 已提交进 fork（HEAD
   07f55d4，15 个文件）；workflow run #1（2026-12-07）被取消：peer 步
   无上限分页全站 feed 跑满 30 分钟、真实后端一步未启动（根因见
   `peer_fetch.py` 头注与 `resubmit_checklist_2026-12-07.md`）。已修好：
   feed 分页硬上限 5 页 / 270 秒、每页打进度、peer 步超时 10 分钟、
   job 超时 60 分钟。下一步：只更新 fork 里的 `backtest/peer_fetch.py`
   与 `.github/workflows/validate_backtest.yml` 两个文件，再手动触发一次
   workflow 实跑（触发与核对清单见 resubmit_checklist）。
2. **社区快照数据源**：已评估，当前 0 可用（见
   `peer_assessment_2026-12-07.md`）。peer_fetch.py 已备好，2027-01-01
   首批题裁决后再跑才有数据。Benchmarking tier 申请已于 2026-12-07
   提交（Metaculus Data Needs Form，非商业机器人路径），等 Metaculus
   回复；获批后若发来 binding 数据共享协议，签之前须先看条款再定。
   若 workflow 实跑发现带 token 也拿不到 history，peer 仍记 n/a。
3. **扩大样本**：验证跑只有 3 题。下一批可把 Fall 已裁决的 120 道题
   按类型分层抽 20–30 道（`fetch_fixtures.py` 已支持任意 post id，
   但裁决值须逐题从公开页核实后登记——API 不返回裁决值）。
4. **P2 研究源**：当前证据是人工整理的 dated 事实；AskNews 免费 key
   仍待总经理确认对外联系一步，领到后研究侧再接。
