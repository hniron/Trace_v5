# HBM 访存 Trace 采集与分析（v5）—— 普通 LD/ST + TMA

本目录是 v5 阶段：在 v4（带 layer_id/相位码）基础上，**补上之前缺失的 TMA 流量**，并给出**严格的"访存图"**。

## 一、为什么做 v5
v4 只抓了普通 load/store（LDG/STG 等），**漏掉了 CUTLASS GEMM 通过 TMA(Tensor Memory Accelerator) 搬运权重/激活的流量**（kernel 名含 `TmaWarpSpecialized`、`SM90_TMA_LOAD`）。所以 v4 热图里"看不到权重被访问"是漏抓 TMA 造成的。v5 把 TMA 也抓进来。

## 二、图的两套语义（务必分清）

| | 访存图（本目录 `v5_*` 的图） | 存储图（v4 的 `*storage*` 那类） |
|---|---|---|
| 颜色含义 | 该层**实际访问到的地址**的真实数据类型 | 该地址**存放了**什么类型 |
| 上色条件 | **只有该层真访问了的地址块才上色**，未访问=白 | 按地址存的东西上色，与是否访问无关 |
| 目的 | 看"每层真正读了/写了哪些地址、是什么" | 看"内存怎么排布、各类型占多大" |

本 v5 的图是**访存图**。

## 三、访存图的画法（v5 最终版）
- **x 轴**：三相位 `[emb] | 层0…47 | [out]`（相位码 100=embed, 0-47=层, 200=output）。
- **y 轴**：地址偏移（0 = KV 池起点，单位 GB）。
- **颜色 = 该格(该层 × 该地址块)实际访问到的地址的"精确数据类型"**（见第四节）。
- **亮度 = 活动量**：普通记录数 + TMA 元素数（对数）。

## 四、边界处理（关键，"彻底清理"embedding 误标）
早期版本按"地址分桶中心"判类型，导致跨在 embedding 张量边界上的桶被误标成 embed（把隔壁权重也涂紫）。v5 改为：
- **逐记录精确判定**：每条记录用其**真实地址**在"张量地址区间"里二分查找，精确归到所属张量类型；**TMA 用每个 tile 的起点地址**精确归类（tile 跨度 < 0.26MB，远小于一个桶，不跨界）。
- 结果：**层列(L0–47)内 embedding 计数 = 0**（embedding 只在 `emb` 相位出现，且是真的嵌入选址访问）；紫色不再出现在任何层。
- 已验证：TMA 起点落在 embed 精确范围=0、TMA 跨度与 embed 相交=0 → **embedding 没被 TMA 访问**。

## 五、TMA 采集与格式（方案A）
- 设备端把 TMA 的 tensor-map 句柄推给 CPU；CPU 用 `nvbit_parse_tma_src_addrs/dst_addrs` 解析出这次传输的**全局地址**。
- 记录粒度（方案A，体积可控）：每个 TMA 传输记一条 `tma_rec_t`(40B)：`grid, layer_id, is_write, start_addr, span, n_elems`（span=元素地址的 max-min，n_elems=元素数）。
- opcode：`UTMALDG.2D/3D/4D`（读）、`UTMASTG.2D/3D`（写）。

## 六、文件与统计

### 数据
| 文件 | 内容 |
|---|---|
| `v5_trace.51233.bin` | 普通 LD/ST，**4,187,095,040 条**（32B/条，含 layer_id） |
| `v5_trace.51233.tma.bin` | **TMA 传输 2986 万条**（40B/条，方案A） |
| `v5_trace.51233.meta` | opcode/kernel 映射 |
| `allocator_map.json` | 本次运行 权重 47.42GB + KV 25GB 精确地址 |
| `v5_Hcat.npy` | 按 7 类精确累计的直方图 (7, 52, 65536) |
| `v5_H.npz` / `v5_meta.npz` | 中间产物 |

### 图
| 文件 | 说明 |
|---|---|
| `v5_tma_weights.png` | **仅 TMA** 权重区访存图（MoE≈67% / attention≈10%） |
| `v5_combined_weights.png` | LD/ST+TMA 权重区访存图 |
| `v5_combined_KV.png` | KV/状态区 |
| `v5_combined_act.png` | 激活区 |

### 各类型活动量（普通记录 + TMA 元素）
| 类型 | 活动量 |
|---|---|
| MoE 专家 | ~570 亿（TMA 主导） |
| attention 权重 | ~129 亿 |
| 激活/workspace | ~80 亿 |
| lm_head | 5.7 亿 |
| 其他权重 | 0.9 亿 |
| KV/状态 | 0.11 亿 |
| embedding | 5504（仅 emb 相位，真实嵌入选址） |

> 关键结论：**权重（尤其 MoE/attention）的 HBM 流量绝大部分来自 TMA**——这是 v4 缺、v5 补上的核心。

## 七、工具（`hbm_trace/`，编译产物 `hbm_trace_v5.so`）
- 在 v2（带 layer_id + 相位码 + decode-only 门控）基础上，加了 **TMA 第二通道**：
  - 普通 LD/ST 走通道1 → `.bin`（32B 记录）；
  - TMA 走通道2（push tensor-map 句柄）→ CPU 解析地址 → `.tma.bin`（40B 记录）。
- 插桩：`instr->isTMAMem()||isTMTensor()` 时注入 `instrument_tma`；否则按原 MREF 注入 `instrument_mem`。
- 相位码沿用：`100=embed, 0-47=层, 200=output`（由 Python 侧 forward hook 打 marker 实现）。

## 八、局限与注意事项
1. **单位不可直接相加**：亮度里"普通记录数"与"TMA 元素数"维度不同（指令/请求 vs 数据元素），联合图只作定性活动量；若要严格，需按字节换算（TMA 每元素字节数需确认）。
2. **本次非洁净收尾**：采集时因工具超时把主进程杀过，普通 trace 32B 对齐完整、TMA 已截到 40B 对齐，但**尾部有少量未 flush**；若要 100% 干净需后台重跑。
3. **TMA 方案A 的取舍**：每传输只记"起点+跨度+元素数"，不逐元素记地址；复杂度低、体积小，但无法在 trace 里逐元素回放（对 HBM 建模按"搬运范围+字节量"足够）。
4. 地址随运行变化，allocator 地图与 trace 必须同一次运行（本目录均是同一次）。

## 九、绘图方法论（最终版：消除"跨层/多层共用色带"歧义）

### 问题根因（为什么旧图会"看起来跨层"）
1. **粗分桶跨张量边界**：地址按固定 bin（1/20MB）聚合，一个 bin 可能横跨两层张量 → 该 bin 只判给一方，另一层访问时也被画到同一带 → 同一条带被多层点亮（假跨层）。
2. **小张量密堆**：norm/路由/scale/shared 等小张量相邻甚至同 bin → 按 bin 中心判归属会错层。
3. **渲染插值/下采样**跨边界混合；按"块中心类型"整体上色。
4. **TMA 解析假象**（见下）。

关键事实：**权重张量在地址上不重叠，任一地址只属于唯一张量/层**。只要"每行只对应单一张量"，就不可能一行被多层点亮。

### 方法（已落地于脚本）
1. **逐记录精确归属**（`analyze_v5b.py` / `analyze_aligned2.py`）：每条访存用其**精确地址**在"张量区间表"中二分查到**唯一所属张量**→ 精确 owner 层 + 类型；不用 bin 中心。
2. **纵轴按张量边界对齐**（`analyze_aligned2.py` + `plot_aligned.py`）：y 轴由张量区间构成，大张量按固定 RES（如 16MB）再细分，小张量各占 ≥1 行；**跨张量处断开，绝不合并** → 每行只属唯一张量，结构性消除"多层共用一行"。
3. **不插值 + 分类上色**：`imshow(interpolation='none')`；颜色=该地址的数据类型（MoE 红 / attention 橙 / scale 黄 / shared 紫 / norm·路由 蓝 / KV 绿 / 激活·workspace 灰）；热图底色**纯白**。
4. **剔除解析假象**：若某记录所属层 L 的 kernel 访问到**别层的权重地址**（物理上不可能，真实跨层≈0）→ 判为 TMA/地址解析假象并丢弃。本次仅命中 **L47**（其约 280 个 `GemmUniversal` grid 解析出"均匀撒到所有层、每层等量 640 条"的假地址）：剔除 regular **9.37M 条** + TMA **70.9 亿元素**；**L0–L46 一条不删**。
5. **断轴图**（`plot_broken.py`）：纵轴按"被访问到的地址段"分段拼接、非等比例；**锯齿断裂符号居中画在纵轴轴线上**；每段仅一个地址标签；kernel 名称放在横轴下方；相邻层列只标"对本层权重"的访问（假象已剔除→右半为空=无越界）。
6. **KV/激活热图**（`plot_kvact.py`）：细对齐分桶、不插值、白底；KV 绿、激活灰。激活/workspace 是**各层复用的同一块 scratch**，故表现为固定地址上的横线（正常）。

### 验证
- 张量对齐后：**每层跨层访问=0（除 L47 假象；剔除后 L47 也=0）**；逐记录精确跨层矩阵对角≈100%。
- 结论：**相邻层之间不存在跨层权重访问**；旧的"拖尾/多层色带"确为绘图/分桶假象。

### 产物（图）
- `v5_layers_aligned_clean.png`：层×地址访存热图（张量对齐、纯白、无假跨层）。
- `v5_L24_kernel.png` / `v5_L25_kernel.png`：L24/L25 权重区（单层×kernel，本层/他层）。
- `v5_L24_alladdr.png` / `v5_L25_alladdr.png`：单层全部访存（断轴，含权重+KV+激活）。
- `v5_KV_aligned.png` / `v5_act_aligned.png`：KV / 激活热度图（同方法）。
- 数据：`v5_aligned_clean.npz`（清洗后张量对齐直方图）。

### 脚本
`analyze_aligned2.py`（精确归属+对齐+清洗）、`plot_aligned.py`/`plot_aligned_clean.py`（层热图）、`plot_broken.py`（断轴单层图）、`plot_kvact.py`（KV/激活热图）。

> 注：如需**根修** TMA 对 grouped-GEMM 的地址解析（而非事后剔除），需改 `hbm_trace` 并重抓一次（约 126GB；当前剩 168GB 可容纳）。对分析而言事后剔除已足够。

## 十、从 trace 到 FPGA 仿真激励的转化方案

目标：为 FPGA 硬件仿真平台（Host FPGA → HBM FPGA，用 MB 级 SRAM 模拟 HBM）提供**统计等价的 decode 访存激励**。原始 125GB trace / 80GB 地址空间**不能直接作为输入**，需抽象为"访存特性指纹 + 生成器"。

### 管线
```
真实 trace → ①特征提取 → ②地址/容量抽象 → ③激励生成 → ④校准验证 ↺
```
交付给 FPGA 的是**紧凑描述符 + 生成器**（KB~MB 级），而非原始 trace。

### ① 提取"访存特性指纹"（通俗详细版）

**什么是"指纹"**：原始 trace 像"所有工人进出仓库的完整监控录像"（125GB）；**指纹 = 从录像里总结出的行为画像**——每层、每类操作，**读/写什么类型、一次搬多大、是"整块搬"还是"东一块西一块"、读还是写、多少并发、落在哪些抽屉(bank/row)**。它很小（KB~MB），却足以让 FPGA 在小仓库里复刻同样的"忙碌/冲突/命中"节奏。

**怎么提取（分步）**：
- **Step0 分桶**：按"层 + 阶段 + 算子类型"分组，如 (L24, MoE GEMM)、(L24, attention/GDN)、(output, lm_head)、(L24, norm)。
- **Step1 逐条贴标签**：每条记录 → ①谁在读(层/kernel)②读什么(用地址查 allocator_map：MoE/attn/KV/激活)③多大怎么搬(LD/ST size、TMA span/nelem)④读/写。
- **Step2 每桶算画像指标**（即指纹）：
  1. **请求大小分布**：LD/ST size 直方图；TMA 每次搬运字节数直方图。
  2. **连续性(run 长度)**：把相邻地址合并成连续块，统计"一次连续搬多少"（区分整块大搬运 vs 碎小随机读）。
  3. **空间散度**：在对象内摊多大范围、几个位置（例：MoE 是 512 个 1.77MB 槽里只碰 10 个）。
  4. **读写比**：权重=读；KV/激活有写。
  5. **时间局部性/复用**：同一地址重复访问的间隔（复用距离）。
  6. **并发度**：多少 CTA/warp 同时发请求（grid/cta/warp），决定能否打满内存。
  7. **地址→bank/row/col 分布**（若知目标 HBM 映射）：每 bank 请求数、行命中 vs 行冲突比例。
  8. **每层/每阶段字节预算与突发性**。

**指纹示例（本项目真实数据）**：
```jsonc
// L24 MoE（grouped GEMM）
{ "type":"moe", "read_bytes":17.7e6, "n_bursts":10, "burst_bytes":1.77e6,
  "contiguity":"每段连续", "spatial":"512槽中散选10个,落在906MB内", "rw":"read" }
// L24 attention/GDN
{ "type":"attn", "read_bytes":55.4e6, "contiguity":"整块连续", "rw":"read" }
// output lm_head
{ "type":"lmhead", "read_bytes":0.62e9, "contiguity":"整块连续", "rw":"read" }
// 激活/workspace
{ "type":"act", "size":"小且瞬时", "reuse":"层间复用同一批地址" }
```

**规模参考（每 token）**：确定性权重≈3.3GB（attention/GDN 2.5 + shared 0.09 + norm/router 0.10 + lm_head 0.62）；MoE 专家≈0.85GB（10/512×48）；合计≈4.2GB/token。

> 全部桶加起来，一个模型 decode 的指纹也就几百个桶 × 十几项统计，非常小；这是后续"地址抽象→激励生成→校准"的输入。

### ② 地址/容量抽象（统计等价映射）
- 定义模拟 DRAM 几何 `channels×banks×rows×cols×burst`，总容量=FPGA SRAM。
- 真实地址 → 模拟地址：**保留低位(burst/col)与 bank 交错规律**，高位用受限范围/哈希压缩：`addr_sim = f(col, bank=hash(中位), row=hash(高位))`。
- 目标：生成流的**每 bank 分布、行命中/冲突率、size 分布**与真实 trace 统计一致（专家"大范围分散读"通过"专家槽↔bank 交错映射"体现，无需真存 80GB）。

### ③ 激励生成（三方案，推荐 C+A 混合）
- **A 统计生成器**：按 `(layer,算子)` 的请求数/size/run/读写/落点分布采样生成；地址用抽象对象表缩放到 MB。输入极小、可实时生成。
- **B 精简回放/地址折叠**：抽代表片段或哈希折叠地址，保留顺序与粒度；时序最真但体积大、折叠需校准。
- **C 结构化模型感知**：用层/算子模板复刻序列，专家路由用热度分布、KV 按上下文增长建模；语义最真、易扩展长上下文。
- 给 FPGA 的每条激励：`{cycle, op(R/W), addr_sim, size, burst, type, src(TMA/LSU)}`；可"描述符+RNG 实时生成"或"预生成紧凑 delta 二进制流"。

### ④ 校准验证
- 指标：size 分布、TMA/LSU 比、读写比、run 长度、复用距离、每 bank 请求数、**行命中率**、bank 冲突率、并发度、每 token/层字节。
- 闭环：生成→跑 FPGA 模型→与 trace 目标对比→调映射/并发/size 分布，迭代到误差达标。

### 当前数据不足，建议补采
长上下文 KV（512/2K/4K）、专家并集与路由热度分布、lm_head/采样占比、必要时 prefill。

### 第一步可交付
`traffic_profile.py`（输出每 `(layer,kernel-type)` descriptor JSON）+ `stim_gen.py`（按 descriptor+DRAM 几何生成激励，并自带与 trace 目标对比报告）。

> 待确认（影响方案收敛）：①FPGA 需要的是"地址+读写+size 流量激励"还是"真实数据搬移"；②目标存储模型是完整 HBM 时序(bank/row)还是仅带宽，容量与 bank 数。

## 十一、完整 bank/row 时序模型的落地方案（纯流量激励 + 数据无关）

目标：FPGA 用 MB 级 SRAM 模拟 HBM 的 bank/row 行为；输入为"地址+读写+大小+到达时刻"的请求流（数据内容无关），用于评估带宽/延迟/行命中/冲突，以及预取/双缓冲对延迟的掩盖。

### 1) SRAM 几何（缩放原则）
- **保留真实**：`row/page 大小`、`column/burst 粒度`、以及**全部时序参数**（tRCD/tRP/tRAS/tRC/tCL/tCWL…，按 HBM 数据手册真实 ns 设置，不缩放）。
- **按容量缩小**：`bank 数`、`每 bank 的 row 数`，使 `banks×rows×row_size = SRAM 容量`。
- **bank 数要足够**：足以体现 bank 级并行（否则会低估并发/带宽）。

### 2) 地址→(bank,row,col) 与重映射
- 用**真实 HBM 解码规则**（channel/bank/row/col 位段，或控制器的哈希/交织）对 trace 绝对地址解码。
- 再把逻辑 `(bank,row,col)` **重映射**到缩小后的几何（如 bank/row 取模或哈希），**校准到 bank 负载分布、行命中率与真实统计一致**。
- 即"统计等价映射"：不要求逐地址相同，而要求 bank 负载/行命中/冲突统计一致。

### 3) 每个 bank 的状态机 + 时序
- 每个 bank 维护：**open-row 标签** + 计时器（tRCD/tRP/tRAS/tRC）。
- 请求处理：
  - 解码 `(bank,row,col)`；
  - 若 `row == open_row` → **行命中**（按 burst 读列，计 tCL）；
  - 否则 → **行冲突**：precharge(tRP)+activate(tRCD) 再访问；期间该 bank 不可服务其它行（**bank 冲突**）。
- 控制器维护各 bank 队列、可**重排**（合并命中同一打开行的请求、分散到不同 bank 以并行、遵守时序）。

### 4) 激励的"顺序/时序"
- 相对顺序按"每层 kernel 顺序"（emb→L0..47→out；层内 norm→attn/GDN→shared→MoE）。
- 需建模**并发（在途请求数）与到达节奏**（每层按字节/目标带宽估算速率、维持在途窗口、允许多 bank 并行）；不能串行逐条发。
- 局限：现有 trace **无时间戳**（只有 grid/cta/warp/地址/大小/layer）。精确到达时序需**补采带时间戳(cycle)的 trace**；否则用"字节/带宽"近似到达节奏并标注为近似。

### 5) 请求粒度与规模
- 一个 decode token ≈ 4.2GB 访存：按 128B 事务≈3300万请求、1KB burst≈420万、16KB≈26万。**"几千~上万请求"只在把每条当 MB 级大 burst 时成立**（会丢 bank/列细节）。
- 要贴 bank/row 行为，需选合适粒度（建议按 burst/事务级），并**按比例缩放请求数/字节**以适配仿真时长。

### 6) 不能循环同一组固定请求
- 每 token/层的 top-10 专家是**内容相关、近似随机**；循环固定序列会高估行命中、低估地址散布/bank 压力。
- 应使用**统计生成器 + 每轮重采样**：专家位置按分布随机（含热点偏斜）、KV 随轮次增长、请求大小/读写/连续度按直方图采样，并叠加**并发窗口**。

### 7) 验证指标（校准闭环）
行命中率、bank 冲突率、每 bank 负载、平均/尾部延迟、带宽、请求大小分布、读写比。生成→跑 FPGA 模型→与 trace 目标对比→调重映射/并发/粒度。

### 8) 实现要点小结
- SRAM = `banks×rows×row_size`；每 bank 一个 open-row 标签 + 真实时序计时器；
- 控制器队列 + 重排 + 时序约束；
- 激励 = 统计生成器（地址/读写/大小/到达）+ 并发窗口；
- 校准到"行命中率/bank 负载/带宽"与真实一致。

---

## 十二、从 trace 到 FPGA payload：精度分层与落地（L0–L3）

> 本节是 §十、§十一 的"精度契约"补充：**payload 该精确到哪一层、哪一层交给建模**，避免"把 kernel 内每个 warp 的每次访存都展开"这种既不必要、也测不准的做法。

### 12.1 先讲清一个事实：trace 是"HBM 之前的请求快照"，不是 HBM 事务流
- 记录点在 **SM / 指令发射**（`inject_funcs.cu` 的 IPOINT_BEFORE），位于 **L1/L2/控制器之前**。每条都是**真实发出**的请求，但最终有没有到 HBM、合并成多大事务、以什么顺序到，由**缓存命中、合并、控制器重排、write-back** 决定。
- 因此：**逐指令"精确" ≠ HBM 事务流**；差距主要落在 **事务粒度、缓存过滤、HBM 时序/顺序**，而**不在主导流量的地址集与字节总量**（每 token 重读 ~4.2GB 权重，远大于 L2，权重基本全 miss、确实打到 HBM）。
- 另一个现有损失：普通记录只存**首 active lane 地址 + 每线程 size**，未存 active lane 数/实际合并事务（`inject_funcs.cu:31-41`）→ 即便不看缓存，warp 的请求 span 也只能近似重建。

### 12.2 差距按维度看

| 维度 | 差距 | 原因 | 对策 |
|---|---|---|---|
| 地址集合 / 字节总量（流式权重） | 小 | 权重流式、复用距离 > L2 | 直接采用（TMA 大 tile 最可信） |
| 事务粒度 / 合并 | 中 | 只记首 lane、无 active lane 数 | 补 `active_lanes` / span |
| 缓存过滤（norm/router/激活/短上下文 KV） | 大 | L1/L2 吸收 | 按类 L2-hit 校准因子过滤 |
| HBM 顺序 / 时序 | 大 | 控制器重排 + 并发 + 写回 | 交给 FPGA 侧 bank/row 控制器建模 |
| 写操作 | 大（时序） | 延迟合并回写 | 同上，按时序模型处理 |

> 判据不是"逐条相同"，而是生成流在 **row-hit / bank 负载 / 带宽 / 延迟分布** 上与实测一致（校准闭环）。

### 12.3 精度分层（逐步加，推荐从 L1 起步）

| 层 | 内容 | 用途 | 结论 |
|---|---|---|---|
| **L0**（已有） | kernel 级总量/类型/地址集合（无时间戳） | 总量、指纹粗粒度 | 已具备 |
| **L1（建议主线）** | per-kernel 时长 + **带时间戳且合并后的 IO 事件** + compute/`mbarrier` 里程碑 | 真实先后、间隔、TMA/LSU 构成、计算-IO 重叠 → 生成 payload 模板 | **精度够用的甜点** |
| **L2（按需）** | 设备端**时间分箱**（每 warp×时间窗的 compute/IO 计数与地址范围） | 全 48 层/全 token 覆盖，体积可控 | 需要全量覆盖时再做 |
| **L3（不建议）** | 逐 warp、逐指令全序 | —— | 并发无全序、指令序≠HBM 序、被扰动、不可复现、体积失控 |

### 12.4 每层的"精确 vs 建模"契约

| 需求 | 做法 |
|---|---|
| 每次访存的**真实顺序** | **宏观阶段级有序**：`prologue → mainloop 迭代 → epilogue`；跨 warp 用**并发/到达率**表达，不追条全序 |
| 数据类型 | 精确（可到张量/类型/NVFP4/scale） |
| 地址 | 精确抓取 + **按 FPGA 容量统计等价映射**（§11.2） |
| 数据量 | 精确到**逻辑 IO op**（TMA tile / 合并后 burst） |
| 访问**间隔** | 分三层：kernel 间（CUPTI 精确）、stage 间（时间戳精确）、请求间（到达率/在途窗口建模） |
| TMA vs LSU | **必须区分**（模式差异最大） |
| compute/IO 重叠 | 用 `mbarrier` wait / MMA 里程碑**近似**，只需重叠比例与宏观时长 |

### 12.5 payload 模板（升级版：结构化模板 + 统计 + 溯源）

```jsonc
GEMM_kernel_payload = {
  "kernel": "grouped_gemm_w13", "layer": 24, "layer_type": "gdn",
  "duration_ns": 612000,              // 实测 per-kernel 时长（精确）
  "src": "TMA", "rw": "read", "dtype": "nvfp4",
  "concurrency": {"tma_outstanding": 4, "active_warps": 8, "arrival": "bursty"},
  "template": {
    "prologue": [ {"type":"io","src":"TMA","addr":"56.2GB","size":"1.77MB","offset_ns":0} ],
    "mainloop": {
      "n_iters": 8,                   // 实测迭代数，不展开成 N 份
      "stages": [
        {"type":"compute_io_overlap","compute_ns":400,
         "io":  {"src":"TMA","addr":"56.2GB","size":"1.77MB"},
         "wait_ns":40}                 // mbarrier 里程碑测得的等待/重叠
      ]
    },
    "epilogue": [ {"type":"io","src":"LSU","addr":"81.0GB","size":"64kB"} ]
  },
  "stats": {                          // 供 FPGA 重采样 + 校准
    "req_size_hist": [ /*...*/ ], "run_len_hist": [ /*...*/ ],
    "bank_load_target": [ /*...*/ ], "rowhit_target": 0.62
  },
  "provenance": {"trace":"v5_*", "token_range":"...", "calib_report":"..."}
}
```

要点：**mainloop 用 `n_iters`+迭代模板**而非全展开；**顺序**用阶段+`offset_ns`、**间隔**用 `offset_ns/delay`+`arrival/outstanding`、**并发**用 `concurrency`；"有迹可循"靠 **provenance + 校准报告**，而非逐条转储。

### 12.6 L1 采集范围与体积（保守起步）

- **建议首采**：1 个 GDN 层 + 1 个 full-attn 层 + output(lm_head)，5–10 个 decode token；固定 prompt、`temperature=0`、单次运行。
- **记录改动**：给两通道加 `%globaltimer`（先存 u64 绝对 ns，正确优先；后续可改 u32 相对 ns 省体积）；补 `active_lanes`；新增 kernel 入口/`EXIT` 锚点与 `mbarrier`/`cp.async.bulk`/MMA 里程碑记录。
- **体积量级**：按每 token ~70M 普通记录估，scoped（2–3 kernel 组 + 少量 token）约 **2–4GB**；全 48 层 × 7 token 约 **20–30GB**；全 48 层 × 全 token（~60）约 **150–200GB**（需先清理旧 trace）。

### 12.7 校准闭环（把"意图"对齐到 HBM 口径）

1. 用 **CUPTI / Nsight Compute** 取每 kernel 的**真实 HBM 读写字节 + L2 命中率**，与 trace 推得的"意图字节"比，得到**按 kernel/类型的缩放与过滤系数**；
2. **TMA 流式权重当骨干**（几乎全 miss、最可信），小复用流量用 L2-hit 校准 + 统计重采样；
3. 把生成激励灌入 bank/row 模型，对 **row-hit / bank 负载 / 带宽 / 延迟** 与真实指标迭代校准，并把误差写进 `calib_report`（溯源）。

> 一句话：**精确到"HBM 口径可校准"的那一层**（L1）；事务化、缓存过滤、HBM 重排属于 FPGA 侧模型职责，不指望更细的指令 trace 来消除。

## 十二、把 trace 转成 host FPGA payload 的方案

目标：把 trace **规整化成"顺序流 + 头"的 payload**，放在 host FPGA 的 512GB DRAM；host FPGA 按序读出记录并翻译成对 HBM FPGA 的请求。**不直接导入源 trace 文件**。

### 1) 总体数据流
```
trace.bin + tma.bin + meta + allocator_map
        │ trace2payload.py（离线转换）
        ▼
payload（host DRAM：Header + 顺序记录流）
        │ host FPGA DMA 顺序读
        ▼
host FPGA 请求生成器：每条记录 → {读/写, addr, bytes, burst} → HBM FPGA
```

### 2) 统一 payload 记录格式（建议 32B 定长，硬件友好）
把 32B(LD/ST) 与 40B(TMA) 统一成一种记录（HBM 模型只需"哪、多少字节、读/写"）：
```c
struct payload_req {   // 32 bytes
  uint8  type;    // 0=LD/ST, 1=TMA
  uint8  rw;      // 0=读(HBM->NPU / NAND->HBM), 1=写
  uint8  layer;   // 相位: 0-47 / 100 / 200
  uint8  flags;
  uint32 bytes;   // 本次搬运字节
  uint32 nelem;   // TMA 元素数(regular=0)
  uint64 addr;    // 起始地址(VA，或减去 addr_base)
  uint32 grid;    // kernel 顺序 id（便于对齐/调试）
  uint32 seq;     // 序号
}; // 28B + pad = 32B
```
Header（几 KB）：magic/version、记录条数、`addr_base`、地址范围、token/prompt 标识、元素字典等。

### 3) 转换规则
- **rw**：regular 按 opcode（LD/STG）判定；TMA 用 `is_write`。
- **bytes**：regular=`size`；TMA=`nelem × 元素字节`（用 allocator dtype），不用 `span`（span 是地址跨度，带 stride 会高估）。
- **addr**：直接用 VA（或统一减 `addr_base` 缩位宽）；VA/PA 说明见 §六。
- **顺序（近似保序）**：以 `grid_launch_id`(kernel 启动序)为主序，同一 kernel 内 regular/TMA 各自文件顺序做 k-路归并；无时间戳，仅"kernel 序 + 通道内序"的近似。

### 4) host FPGA 侧如何使用
1. DMA 从 DRAM 按 32B 流式读记录（可多队列/双缓冲）。
2. 请求生成器：`LD/ST` → 发 `{rw,addr,bytes}`；`TMA` → 发一次"从 addr 起搬运 bytes 的突发"。
3. 可选按带宽/`grid` 顺序节流；512GB 可分段存多个 payload（按 prompt/token 建目录切换）。

### 5) 定量（单 token）
- regular ≈ 70.9M 条，TMA ≈ 0.5M 条 → 统一 32B 共 ≈ **71.4M 条**。
- payload ≈ **71.4M × 32B ≈ 2.29 GB**（+header）。
- 512GB DRAM：单 token 仅 0.45%；可放 ~223 个 token；**整段 57 token ≈130GB 也放得下（~25%）**。

### 6) 关键注意（真实 vs 近似）
1. **regular 是"每 warp 一条、首 lane 地址"的采样**：非逐线程/完整地址；`size` 为单 lane 字节。近似用法：一条记录发一次 `{addr,size}`；更真实：按活跃 lane 数展开成 coalesced 段（需补 lane mask 或按 32 近似）。
2. **TMA 用 `nelem×itemsize` 当 bytes**，不用 span。
3. **VA vs PA**：payload 存 VA；HBM 若只做地址→bank/row 统计，用 VA 作逻辑地址即可；要真实 PA 需页表映射。
4. **顺序近似、无 cycle 时序**；精确时序需补时间戳或换采集方式。
5. **trace 是请求流，不是 HBM 实际字节**；命中/冲突由 HBM FPGA 的 cache 模型决定。

### 7) 下一步
1. 写 `trace2payload.py`：选 token（regular 200→100、TMA 47→0 切分）→ 解码两通道为统一 32B → 按 `grid` k-路归并为单顺序流 → 写 `payload.bin`(Header+records) 并打印统计。
2. 先做**单 token**（≈2.29GB）验证，再扩到 19 token（≈43.5GB）或全 57（≈130GB）。
3. 给出 host FPGA 侧 reader/生成器规格：32B 解析、DMA 流、对 HBM FPGA 的 `{rw,addr,bytes,burst}` 时序。

## 十三、payload 整条链路详细拆解（Header → 存入 DRAM → DMA 读出 → 请求生成）

### 13.1 Header（几 KB）的作用
Header 是 payload 的"文件头/目录/说明书"，放在 payload 区起始固定位置，上电先读：
- `magic + version`：格式与兼容性；
- `record_size(=32)`、`n_records`：记录大小与总条数（DMA 据此知道**何时停**）；
- `addr_base / addr_min / addr_max`：地址基准与范围（还原/校验地址）；
- `token / prompt 标识`：该 payload 属于哪个 token/prompt；
- 元素尺寸字典（可选）：TMA 的 `nelem→bytes` 换算；
- `flags`：如"regular 首 lane 采样""大小端""是否多段"；
- segment 目录（可选）：一段 DRAM 内放多段 payload 时，存每段 `{base,count}`；
- checksum（可选）：完整性校验。

### 13.2 32B payload 如何存进 FPGA DRAM
DRAM 掉电易失，加载路径三选一：
1. **主机 PC 经 PCIe 写入**（最常见）：PC 用 **XDMA/QDMA** IP，把 `payload.bin` 经 PCIe→AXI→内存控制器→DRAM，写到固定基址 `B`；
2. **SoC FPGA 板载 CPU** 直接 `memcpy` 到 DRAM 物理地址；
3. **Flash/eMMC 持久化**，上电再拷到 DRAM。

布局：
```
DRAM 基址 B:
  [ Header (4KB, 32/64B 对齐) ]
  [ Records[0..N-1]，每条 32B，按 DRAM burst(256/512B) 成组对齐 ]
  [ (可选) 第二段 payload ... ]
```
记录 32B 对齐、并按 256/512B 成组便于 DRAM 突发读；多 token 用 Header 的 segment 目录分基址。

### 13.3 DMA 读出：官方 IP 还是自定义
- **主机→DRAM 加载**：用官方 IP 最省事（XDMA/QDMA、AXI DMA/MCDMA）。
- **DRAM→请求生成器（回放读）**：可用 **AXI Datamover / AXI MCDMA / AXI4 读 Master + MIG**；也常**自定义 AXI 读引擎**（因需按 32B 记录框、特定速率/背压）。
- 推荐：PCIe/DRAM 控制器用官方 IP；payload 读取器用 AXI Datamover 或自定义 AXI 读 master + **双缓冲/多队列 FIFO**（多 outstanding 突发隐藏 DRAM 延迟）。
- 注意：**逻辑上"按 32B 流式读"，物理上 DRAM 一次突发读 256/512B**（一批 8/16 条），片上再拆成 32B。

### 13.4 请求生成器：怎么用 32B、发出什么请求
解析每条 32B：
```c
payload_req: type(1) rw(1) layer(1) flags(1) bytes(4) nelem(4) addr(8) grid(4) seq(4)
```
- `type=LD/ST` → 发 `{op=rd/wr, addr, bytes}`；
- `type=TMA` → 发"从 addr 起搬运 bytes 的突发"（bytes=nelem×itemsize）。

发给 HBM FPGA 的请求格式二选一：
1. **简单命令 FIFO / AXI-Stream**（推荐）：`{valid, ready, op(读/写), addr[64], bytes[32], tag[16]}`；HBM FPGA 自己算 `(channel,bank,row,col)` 与时序/缓存。
2. **AXI4 Master**：读 `AR{araddr,arlen,arsize,arburst}`；写 `AW+W+B`；一条记录可能拆多个 burst。

流控：HBM FPGA 用 **credit/ready 反压**；生成器据此限速（可按目标带宽节流）。记录带 `tag/seq` 跟踪完成。顺序：**payload 记录顺序 = 请求顺序**；一条 TMA 的多个 burst 要连续发出/同 tag。

### 13.5 端到端流程
```
① 离线：trace.bin/tma.bin → trace2payload.py → payload.bin (Header + N×32B)
② 加载：PC ─(PCIe/XDMA)→ 内存控制器 → host FPGA DRAM 基址 B
③ 初始化：读 Header(B) → n_records、addr_base、segment 目录 → 配置生成器
④ 运行：DMA 以 AXI 突发读入一批(如 512B=16条) → 双缓冲 FIFO
⑤ 生成器逐条解析 → LD/ST:{rd/wr,addr,bytes}；TMA:{rd/wr,addr,bytes}突发
        → 命令 FIFO/AXI 发 HBM FPGA（tag/credit 流控，可选节流）
⑥ HBM FPGA 算 bank/row/col、模拟 cache/行缓冲/时序、返回完成/credit
⑦ 计数到 n_records → 本段结束；切下一段（多 token）
⑧ 统计：带宽/延迟/命中/冲突，与 trace 目标对比
```

### 13.6 易踩的点
1. **DRAM 读带宽要够**：单 token payload≈2.29GB，若"实时"回放(≈52ms) → host DRAM 读取≈44GB/s；更快回放需更多通道/更宽位宽。
2. **对齐**：32B 记录、DRAM burst 256/512B 对齐；跨 burst 记录需 FIFO 重组。
3. **VA/PA**：payload 存 VA；HBM FPGA 做 bank/row 统计可用 VA 作逻辑地址；要真实物理布局需页表映射。
4. **regular 是首 lane 采样**：一条 warp 记录只含首 lane 地址；更真实可按活跃 lane 数展开为 coalesced 段。
5. **TMA 用 bytes=nelem×itemsize**，不用 span。
6. **必须有流控**：HBM FPGA 处理慢要反压，否则 FIFO 溢出/丢请求 → 仿真不准。
