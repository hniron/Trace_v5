# Payload 设计问答记录（payload/Q&A）

> 记录围绕"trace → payload → host FPGA 回放 → 对 HBM FPGA 下发请求"的关键问答。配套文档：`payload.md`（规格与执行参考）、`host_fpga_arch.png`（架构图）。

---

## Q1. Header（几 KB）作用？32B payload 怎么存进 FPGA DRAM？DMA 用官方 IP 还是自定义？请求生成器怎么用 32B 发请求？整条链路？

**Header 作用**：payload 的"文件头/目录/说明书"，放 payload 区起始，上电先读：
- magic/version（格式与兼容）；record_size、n_records（DMA 何时停）；
- addr_base/addr_min/addr_max（地址基准与校验）；
- token/prompt 标识、元素尺寸字典（TMA nelem→bytes）；
- flags（首 lane 采样/大小端/多段）、segment 目录（多段 base/count）、checksum。

**存进 DRAM**：DRAM 掉电易失，三条路径：
1. 主机 PC 经 **PCIe（XDMA/QDMA）** 写入板载 DRAM 固定基址（最常见）；
2. SoC FPGA 板载 CPU `memcpy`；
3. Flash/eMMC 持久化，上电拷入 DRAM。
布局：Header(4KB) + 连续 16B 记录（按 256/512B 成组、对齐）；多 token 用 segment 目录。

**DMA**：
- 主机→DRAM 加载：官方 IP 最省事（XDMA/QDMA、AXI DMA/MCDMA）；
- DRAM→请求生成器（回放读）：AXI Datamover / MCDMA / AXI Read Master + MIG；也常**自定义 AXI 读引擎**（按 16B 记录框、速率/背压）。
- 推荐：PCIe/DRAM 控制器用官方 IP；payload 读取器用 Datamover 或自定义 AXI 读 master + **双缓冲/多队列**。
- 逻辑"按 16B 流式读"，物理"DRAM 一次突发 256/512B（8/16 条）"，片上再拆 16B。

**请求生成器**：解析每条 16B：
- `type=LD/ST` → 发 `{op=rd/wr, addr, bytes}`；
- `type=TMA`（已展开为块）→ 发突发 `{op, addr, bytes}`。
对 HBM FPGA 的接口：命令 FIFO/AXI-Stream（推荐）`{valid,ready,op,addr,bytes,tag}`，或 AXI4（AR/AW burst）。带 credit 流控、可选节流；payload 顺序 = 发请求顺序。

**端到端**：文件→PCIe 写 DRAM→读 Header 配置→DMA 突发读 16B→解析→发请求→HBM 响应/反压→计数结束/切段→统计。

---

## Q2. host FPGA 的架构与设计规划（模块、接口、吞吐、bring-up）

架构图：`payload/host_fpga_arch.png`。核心链路：
**PC→PCIe→MemCtl→DRAM(512GB)→DMA Reader→Ping-Pong FIFO→Record Parser→Request Generator→Cmd Interface→HBM FPGA**；右侧 Credit/Pacing 反压与 Perf 统计；左侧 Control/Config 配置。

模块：PCIe IP、AXI Interconnect、Memory Controller(MIG)、DRAM、Control/Config、Payload DMA Reader、双缓冲/多队列 FIFO、Record Parser、Request Generator、Credit/Pacing、Cmd Interface、Perf Counters。

关键设计：
- prefetch/LD 调度（先整 tile 预取再 LD，或流水；tag/依赖表）；
- 双缓冲/多队列隐藏 DRAM 延迟；async FIFO 跨时钟；
- credit 反压 + token-bucket 节流（200/320GB/s）；
- 顺序 = payload 顺序；错误处理（Header 校验、越界、溢出、超时）。

吞吐预算（关键）：单 token（TMA 128B 展开）≈1.365 亿条 16B；实时 52ms → DRAM 读≈42GB/s、记录率≈2.6G/s（单 lane 远不够）。→ 接受非实时模拟 / 并行 4–8 lane + 多 AXI 端口 / 粗化块 / pacing。

bring-up：P0 加载+Header；P1 DMA→Parser 测带宽；P2 regular LD/ST+流控；P3 TMA 展开 prefetch/LD；P4 pacing/统计/多段；P5 优化。

---

## Q3. 精简 payload（只留 type/rw/bytes/addr）；TMA 拆成 prefetch+LD；regular 粒度？16B/8B？type 1 bit 够吗？

**精简**：只留 `type/rw/bytes/addr` 可行；建议记录 **16B**：`{type:u8, rw:u8, pad:u16, bytes:u32, addr:u64}`（type∈{LD/ST, PREFETCH}）。

**regular 粒度**：**不是 128/256B**。每条记录 = 一个 **warp 的一条访存指令**，地址取**首活跃 lane**，`size` 为**每 lane 字节**（1/2/4/8/16B）。即 regular 是"warp 指令级、首 lane、1~16B 采样"，不是逐线程全地址，也不是 cache line 级。
- **不建议**强行归一成 128/256B；用"同一记录结构、bytes 可变"即可；由请求生成器按 HBM 接口拆/并 burst。

**TMA 展开**：`bytes = nelem × itemsize`（itemsize 由 dtype：uint8/fp8=1、bf16=2、fp32=4；KV=1），按 **128/256B** 切块；每块生成 **PREFETCH + LD**；**先整 tile 预取再 LD（或流水：prefetch 下一块 + LD 当前块）**，不要 prefetch A/LD A 紧邻。

**16B 设计考虑**：不是为了位宽刚好，而是**16B 对齐、AXI 128-bit beat 友好、256B burst=16 条、字段字节对齐易解析**。逻辑上可 bit-pack 到 **8B**（addr 用相对 base 偏移 40b + bytes 12b + type1 + rw1）以减半体积、代价是片上解包与 base 加法。默认 16B。

**type 1 bit**：payload 是**存储编码**（字节对齐，uint8 便于解析/DMA）；**FPGA 内部请求**是电路信号，可用 1-bit type/rw + addr + bytes + tag，两者不同层，不矛盾。

---

## Q4. TMA 只和 MoE/attn 有关吗？MoE/attn 是 TMA+LD 混合读吗？

**不止 MoE/attn。** 按 trace（每 token 均值）：

| 类型 | TMA(trace) | regular(trace) |
|---|---|---|
| MoE | 0.918GB | ~0 |
| attention | 0.221GB | 0.071GB |
| shared_expert | 0.083GB | ~0 |
| 激活/workspace | 0.168GB | 0.226GB |
| lm_head | 0 | 0.019GB |

- TMA 覆盖：**MoE、attention、shared_expert，以及激活/workspace 的 tile**（不只 MoE/attn）。
- **MoE ≈ 全部 TMA**；**attention = TMA + LD 混合**；shared 走 TMA；**lm_head 走 regular**（非 TMA）。
- 重要前置：regular 是"首 lane 采样"，且工具**漏抓 `cp.async/LDGSTS`**，所以 attention/lm_head 真实读取量被低估（attention 真实约 2.5GB/token，trace 只见 ~0.3GB）；"混合比例"仅定性，精确需补抓。

---

## Q5. 命令接口是 117 bit？AXI-Stream 没 ID？怎么切分命令（会不会切到中间）？何时开始接收？端到端握手例子？outstanding 多大？

**位宽**：命令**数据 115 bit** = `op[2]+rw[1]+addr[64]+bytes[32]+tag[16]`；`valid/ready` 是握手信号不计入（所以不是 117）；建议**打包成 128-bit beat**。

**128-bit 布局**：`[1:0]op, [2]rw, [66:3]addr, [98:67]bytes, [114:99]tag, [127:115]预留`。

**AXI-Stream 的 ID**：AXI4-Stream 有**可选** `TID/TDEST`（非必需）；**事务匹配用命令里的 `tag`**，不是靠 TID；多 lane 可用 TID 或每 lane 独立 stream。

**切分/定界**：**定长 128-bit、一 beat 一条命令、`TLAST=1`**。AXI-Stream 按 beat 原子传输：接收端在 **`TVALID & TREADY` 的时钟沿一次性锁存整个 128-bit beat**（=一条完整命令），**不会切到命令中间**。`TVALID` 拉高后 `TDATA/TLAST` 必须保持到 `TREADY`，协议保证对齐。只有"串行字节流/宽度不齐且无帧"才需找起止。

**何时开始接收**：复位/配置后 HBM 拉高 `TREADY`；真正开始是**第一次握手**（TVALID&TREADY），之前一个 bit 都不收。

**端到端例子**（outstanding=64）：
1. 配置寄存器（payload_base、n_records、addr_base、chunk、OUTSTANDING_LIMIT=64），`CONTROL.start=1`。
2. HBM 拉高 TREADY；host DMA 读记录→`cmd0{LD,addr,bytes=8,tag=0}`，TVALID=1,TLAST=1。
3. 握手沿 HBM 锁存整条 cmd0（tag=0）；队列满则拉低 TREADY，host 保持 cmd1 不变等待。
4. host 连发 tag=1..63（在途≤64）；HBM 每条解析入模型，完成后回 `ack{tag,status=done,type}` + `credit{class,count=1}`；host 按 tag 释放、按 class 补额度。
5. TMA 展开：先发 PREFETCH 组（tag 100..），收其 ack 后再发 LD 组（tag 200..）；或流水（prefetch 下一块时 LD 当前块）；用 tag/依赖表保证"某块 LD 只在其 PREFETCH done 后发"。
6. 发完 n_records 且收齐 ack → STATUS.done；读统计；多段则切下一段。

**outstanding**：Little 定律 `O ≈ 请求率 × 处理延迟`（如 1.5G/s × 200ns ≈ 300 → 取 256/512）；先取 64/128 验证再调大；tag 16-bit 最多 65536。

---

## Q6. credit 是 HBM FPGA 返回给 host FPGA 的吗？怎么用？

**是**，HBM FPGA → host FPGA 的流控信号。

**作用（与 TREADY 区别）**：TREADY 是**每拍即时反压**；credit 是**每类"还能有几条在途"的额度**，限制 outstanding、可按处理速率/带宽节流。

**用法**：每类 `{LD,ST,PREFETCH}` 一个计数器：
```
credit[class] = 初始额度（=队列深度 或 OUTSTANDING_LIMIT）
发一条 class：需 credit[class]>0，发送后 --；为 0 则停发等待
收到 credit 返还 {class,count}：credit[class]+=count
```
**返还时机**（二选一）：
- **入队即返还**：限制输入队列占用；
- **完成即返还**：限制在途处理数，且返还速率=吞吐（推荐，贴合"按 DUT 吞吐反压"）。
**credit ≠ ack**：ack 带 `tag` 用于事务完成匹配；credit 带 `class+count` 用于额度。二者可同时发但概念不同。

**例子**：`credit[LD]=64, credit[ST]=8, credit[PREFETCH]=32`；发 prefetch 扣、完成返还；PREFETCH/LD 用不同 class 分别按 320/200GB/s 速率返还，即可分别节流两条链路。

**注意**：按 class 分开（避免预取挤占读）；初始额度=缓冲深度；防死锁（prefetch 与 LD 独立额度）；计数位宽/丢返还对账；用 Little 定律定初始额度（64→256/512）。

---

## Q7. 想让 host FPGA 在"专家路由"访存全部下发并 HBM 应答后，再下发 MoE 专家读取（prefetch+LD），怎么控制？好做吗？

**好做。** 用 payload 里的 **BARRIER 记录 + host 排空等待**实现，不需要改 AXI-Stream 协议。

**做法**：
1. payload 的 `type` 扩展：`0=LD/ST, 1=PREFETCH, 2=BARRIER`。BARRIER 表示"继续之前先把已下发命令全部 ack 完成"。
2. **转换时插入**：每层顺序为 `[attention 相关命令（可早发）] → [路由命令(router/topk)] → <<BARRIER>> → [MoE 专家 PREFETCH 组 + LD 组]`。因 payload 已去掉 layer/grid，必须由转换脚本固化该边界。
3. **host 状态机**：维护 `outstanding_global`（已发未 ack 数）；遇 BARRIER → 停止下发新命令 → `while outstanding>0 等待 ack` → 归零后继续。
4. **两种粒度**：先做**全局 drain**（等所有在途命令 ack，简单，一个计数器）；更优是**按组 drain**（命令带 group_id，只等该组，允许 attention 等独立流继续）。
5. **与 credit/TREADY 区别**：BARRIER 等的是 **ack（完成）**，不是 credit（额度）；TREADY/credit 仍负责即时反压与在途上限。

**注意/代价**：
- 强顺序会**缩小专家预取窗口**（专家 prefetch 只能在路由 ack 后开始），对应之前的 **W2（路由完成→MoE 开始）**；需确认 W2 足够（batch=1 粗估 0.5–0.6ms，预取≈0.4ms，紧但可行）。
- 不要把 attention 预取也卡在路由后（不依赖路由）。
- ack 要可靠（超时/重试/错误位），防 BARRIER 永久等待。
- 组内仍保持"专家先 PREFETCH 全部、再 LD 全部（或流水）"，与 BARRIER 叠加成：**路由完成 → 专家预取 → 专家读**。

（详细定义与伪代码见 `payload.md` §15。）
