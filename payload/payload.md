# Payload 规格与执行参考（trace → host FPGA 回放）

> 本文件是"把 trace 转成 host FPGA payload、并由 FPGA 下发请求"的**约定 + 可执行步骤参考**。
> 约定要点：**payload 记录只保留 `type / rw / bytes / addr`**（不含 layer/grid 等模型信息）；**TMA 展开为 `prefetch + LD`**，采用 **128B/256B 粒度**，顺序为"先预取后读（或流水）"，**不做 `prefetch A, LD A` 紧邻**。

---

## 1. 目标与范围
- trace：v5 采集（`v5_trace.*.bin` 普通 LD/ST + `v5_trace.*.tma.bin` TMA），**decode 阶段**。
- 目标：在 host FPGA 的 DRAM 中存放"顺序流转 payload"，host FPGA 顺序读出并翻译成对 HBM FPGA 的请求。
- 先支持 **单 token**（≈2–3GB）验证；可扩展到一个 prompt 的 19 token 或全部 57 token。
- 不关注：模型层/算子归因（layer/grid 不入 payload）。顺序保留在"记录的文件顺序"中。

---

## 2. 输入数据
| 文件 | 用途 |
|---|---|
| `v5_trace.51233.bin` | 普通 LD/ST，32B/条（`grid,cta,warp,opcode,addr,size,layer`） |
| `v5_trace.51233.tma.bin` | TMA，40B/条（`grid,layer,is_write,start,span,nelem`） |
| `v5_trace.51233.meta` | `OPCODE id name` / `KERNEL grid name` |
| `allocator_map.json` | 权重张量 `{name,ptr,nbytes,shape,dtype}` + KV 区间（同一次运行） |

**token 切分**：
- 普通通道：`layer==200 → layer==100` 为 token 边界（`prev==200 & cur==100`），每步一个 token。
- TMA 通道：`layer` 从 `47 → 0` 的**大幅回退（Δ<-40）**为 token 边界。
- 两通道按时间顺序 token 编号对齐（v5：普通 59、TMA 57，取公共前缀 k=0..56）。

---

## 3. Payload 文件总体布局
```
[ Header（4KB，起始对齐）]
[ Record[0] ]  16B
[ Record[1] ]  16B
...
[ Record[N-1] ]
（可选）[ 段2 Header+Records ] ... 多 token 时用 Header 的 segment 目录
```
- 小端序；record 16B 对齐；建议按 **256/512B** 成组对齐（16B×16=256B 便于 DRAM burst）。
- 若同一 DRAM 放多段（多 token/多 prompt）：Header 内 `segment[]` 描述每段 `{base_bytes_offset, n_records}`；回放时按段切换（设置 DMA 起址与计数）。

---

## 4. Header 定义（建议 4KB，字段按需扩展）
| 偏移 | 字段 | 类型 | 说明 |
|---|---|---|
| 0x00 | magic | u32 | 例如 `0x50594C44` ("PYLD") |
| 0x04 | version | u16 | 格式版本 |
| 0x06 | record_size | u16 | =16 |
| 0x08 | n_records | u64 | 记录总数（含 TMA 展开后的记录） |
| 0x10 | addr_base | u64 | 地址基准（若 addr 存相对偏移则加回；否则填 0） |
| 0x18 | addr_min | u64 | 最小地址（校验/统计） |
| 0x20 | addr_max | u64 | 最大地址 |
| 0x28 | token_id | u32 | token 编号（可选） |
| 0x2C | flags | u32 | bit0: regular 为首lane采样; bit1: 小端; bit2: 含TMA展开; bit3: 8B打包(见§6) |
| 0x30 | chunk_bytes | u32 | TMA 展开粒度（128 或 256） |
| 0x34 | n_segments | u32 | 段数（单段=1） |
| 0x38 | seg_offset | u64 | segment 目录文件偏移 |
| 0x40 | itemsize_hint | u8[?] | 可选：类别→元素字节的提示（调试用） |
| 0x100 | checksum | u32 | 可选：payload 内容的 CRC32 |
> Header 的作用：告诉硬件"多少条、从哪起到哪停、地址基准、如何解释、是否多段"。

---

## 5. Record 定义（16B，推荐）
```c
struct payload_req {     // 16 bytes, little-endian
  uint8  type;     // 0 = LD/ST ; 1 = PREFETCH
  uint8  rw;       // 0 = read ; 1 = write   (PREFETCH 恒为 read)
  uint16 pad;      // 0
  uint32 bytes;    // 本次请求字节数
  uint64 addr;     // 起始地址（VA；或相对 addr_base 的偏移，见 flags）
};
```
- `type`：`LD/ST`（直接对 NPU↔HBM 的读写）/ `PREFETCH`（NAND→HBM 的预取，读）。
- `rw`：读/写。`PREFETCH` 只用 read。
- `bytes`：本次搬运字节数（regular=指令 size；TMA 展开块=块长）。
- `addr`：起始地址（VA）。

> 为什么 16B：**16B 对齐 + 128-bit AXI beat 友好；256B burst 正好 16 条；字段字节对齐便于 RTL/软件解析**。不是为了"位宽刚好"。
> 如追求更小体积，可用 **8B 位打包**变体（见 §6），但需片上解包。

---

## 6. 可选：8B 位打包记录（省体积）
```c
// 64-bit 位域（相对 addr_base 的偏移）
// [63:24] addr_offset (40b, 最大 1TB)
// [23:12] bytes       (12b, 1..4095)
// [11]    rw
// [10]    type
// [9:0]   tag/reserved
```
- 体积约减半（16B→8B），代价：地址用相对偏移、片上要加 base 与位移解包；`bytes>4095` 需额外编码（如 chunk≤256 或 4095 足够）。
- **默认推荐 16B**；仅当 DRAM 读取带宽/容量成为瓶颈时改用 8B。

---

## 7. 转换规则（`trace2payload.py`）

### 7.1 regular LD/ST → Record
- `type = 0 (LD/ST)`
- `rw`：由 opcode 名称判定：`LDG*/LD*`→read(0)；`STG*/RED*/ATOM*`→write(1)。
- `addr = record.addr`（VA）
- `bytes = record.size`（**注意**：这是"每 warp 指令、首 lane"的 size，代表 1~16B；不是 128B line）
- 直接输出一条 16B 记录。
- **不做**强制 128/256B 归一（保持真实粒度）；由 FPGA 请求生成器负责按接口需要拆 burst。

### 7.2 TMA → (PREFETCH + LD) 展开
1. 求 tile 字节：`tile_bytes = nelem × itemsize`（itemsize 由起始地址所属张量 dtype 决定：`uint8/float8=1, bf16=2, fp32=4`；KV fp8=1；激活缺省 bf16=2）。若无法取 dtype，退回 `span`（仅作近似，注意 stride 会高估）。
2. 把 `[start, start+tile_bytes)` 按 **CHUNK（128 或 256B）** 切成块 `A,B,C,...`。
3. 每块生成**两条**记录：
   - `PREFETCH`：`type=1, rw=0, addr=chunk_start, bytes=chunk_len`
   - `LD`：`type=0, rw=0, addr=chunk_start, bytes=chunk_len`
4. **顺序（重要）**：
   - 推荐 **"整 tile 先全部 PREFETCH（A,B,C…），再全部 LD（A,B,C…）"**；
   - 或**流水**：`PREFETCH 下一块` 与 `LD 当前块` 交错（预取 B 时读 A）；
   - **禁止** `PREFETCH A, LD A, PREFETCH B, LD B…` 紧邻（LD 会等 PREFETCH，起不到预取作用）。
5. `is_write`：TMA 目前都是读（global→shared）；若遇到 `is_write=1`，按写处理（展开成 ST）。

### 7.3 顺序与合并（两通道 → 单顺序流）
- 以 **`grid_launch_id`（kernel 启动序）为主序**：kernel g 的记录在 g+1 之前。
- 同一 kernel 内：regular 与 TMA 各自按**文件内顺序**做 **k-路归并**（近似；无时间戳）。
- 每个 TMA 记录展开出的 prefetch/LD 块，作为该 TMA 在归并序列中的"一组"连续输出（组内按 §7.2 顺序）。
- 最终写入顺序 = payload 记录顺序 = FPGA 下发顺序。

### 7.4 生成流程
```
for token in selected_tokens:
   读取该 token 的 regular 记录（file order）+ TMA 记录（file order）
   k-路归并（按 grid，再通道内序）得到事件序列
   for 事件:
      regular -> 输出 1 条 16B
      TMA     -> 读取 itemsize/CHUNK，展开为 prefetch-all + LD-all 的 16B 记录组
   写 Header（n_records = 实际写出条数；chunk_bytes；addr_base/min/max；flags）
   写 records 到 payload.bin（或 DRAM 镜像文件）
```
- `addr_base`：若 addr 直接存 VA，则填 0；若改存相对偏移，则填基址。

### 7.5 regular 可选"更真实展开"
- 当前 regular 是"首 lane + 单 lane size"，不是整 warp 字节。若需更接近真实流量（可选）：
  - 记录时**补活跃 lane 数**（需改工具），或用固定 32 近似：`bytes ≈ size × active_lanes`，`addr=首 lane`；输出为一条较大 bytes 的 LD/ST（甚至可铺成 coalesced 段）。
  - 默认**不展开**（保守、保持原始采样语义）。

---

## 8. FPGA 侧执行参考

### 8.1 加载 payload 到 DRAM
- 方式 A（推荐）：主机 PC 经 **PCIe XDMA/QDMA** 把 `payload.bin` 写入 host FPGA DRAM 基址 `B`（经 AXI→内存控制器→DRAM）。
- 方式 B：SoC FPGA 板载 CPU `memcpy` 到 DRAM。
- 方式 C：payload 存 Flash/eMMC，上电拷到 DRAM。
- 保证 16B/256B 对齐；记录连续。

### 8.2 读 Header → 配置
- 读 `B` 处 Header：取 `n_records`、`record_size`、`addr_base`、`chunk_bytes`、`segment[]`、`flags`。
- 配置请求生成器：起始记录指针、总条数、地址基准、是否 8B 解包、节流参数。

### 8.3 DMA 读记录
- 从 DRAM 以 **AXI 突发（256/512B）** 读取一批（如 256B=16 条），进入 **FIFO**。
- **双缓冲/多队列**：多个 outstanding 突发隐藏 DRAM 延迟，保持连续供给。
- 注意：**逻辑按 16B 出记录，物理按 256/512B 突发读**。

### 8.4 请求生成器（16B → 内部请求）
- 内部请求（电路信号，可按最小位宽）：
```
{ valid, ready, type[1], rw[1], addr[64/52], bytes[16/32], tag[8/16] }
```
- 解包 16B record：得到 type/rw/bytes/addr（若 8B 打包则加 base 解包）。
- 映射到 HBM FPGA 接口（二选一）：
  1. **命令 FIFO / AXI-Stream（推荐）**：`{valid,ready,op,addr,bytes,tag}`；HBM FPGA 自算 `(channel,bank,row,col)` 与时序/缓存。
  2. **AXI4 Master**：读 `AR{araddr,arlen,arsize,arburst}`；写 `AW+W+B`；必要时把 `bytes` 拆成多个 burst（128/256B）。

### 8.5 语义与依赖
- `PREFETCH`：**NAND→HBM**（读），把块放入 200MB HBM cache。
- `LD/ST`（type=0, rw=0/1）：**HBM→NPU** 读 / **NPU→HBM** 写。
- **依赖**：同一 tile 的 PREFETCH 组应先于对应 LD；用 **tag/credit** 保证 LD 在 PREFETCH 完成后（或在 cache 命中时直接读）。
- **流控**：HBM FPGA 用 credit/ready 反压；生成器据此节流（可按目标带宽，如 NPU↔HBM 200GB/s、NAND↔HBM 320GB/s）。
- **顺序**：payload 记录顺序 = 下发顺序；一条 TMA 展开出的组保持组内顺序（prefetch 组 → LD 组）。

### 8.6 结束与切换
- 计满 `n_records` → 本段结束；若有 `segment[]`，切到下一段（更新 DMA 起址与计数）。
- 统计：带宽、延迟、cache 命中/冲突、PREFETCH 命中率等。

---

## 9. 定量与容量（单 token，估算）
- regular：≈ **70.9M 条**（首 lane 采样）。
- TMA：trace ≈0.5M 条；按"真实权重约4.2GB、128B 粒度"展开 ≈ **3280万块 ×2（prefetch+LD）≈6560万条**。
- 记录总数 ≈ 70.9M + 65.6M ≈ **136.5M 条**；16B/条 ≈ **2.18GB**（8B 打包 ≈1.09GB）。
- 512GB DRAM：单 token ≈0.43%；可放 ~230 个 token；整段 57 token ≈124GB 也放得下。

> 若只用 trace 里 TMA 的 1.4GB（受漏抓影响）展开，条数与体积更小；**建议以"真实权重 4.2GB"为准**以保真。

---

## 10. 易踩点（务必检查）
1. **regular 粒度**：是"warp 指令、首 lane、1~16B"，**不是 128/256B**；不要误当 line 级。
2. **TMA tile 用 `nelem×itemsize` 当 bytes**，不要用 `span`（stride 会高估）。
3. **stride tile**：当前按连续近似；2D 激活会略失真；要精确需采集端补 stride/逐段地址。
4. **prefetch/LD 顺序**：先预取后读或流水，**不要紧邻 prefetch A/LD A**。
5. **流控必须**：HBM FPGA 慢时反压，否则 FIFO 溢出/丢请求。
6. **对齐**：16B 记录、256/512B 成组；跨突发记录需 FIFO 重组。
7. **DRAM 读带宽**：实时回放单 token（≈2.18GB / ~52ms）需 ≈42GB/s 读取；更快回放需更多通道/更宽位宽。
8. **地址基准**：明确 addr 存 VA 还是相对偏移（flags/addr_base），避免硬件加错基址。

---

## 11. 执行步骤清单（可直接照做）
1. **建转换脚本** `trace2payload.py`：
   - [ ] 参数：`--token k` / `--chunk 128|256` / `--pack16|--pack8` / `--tma-order prefetch-then-ld|pipeline`。
   - [ ] 读 meta（opcode/kernel）、allocator（dtype/itemsize、KV）。
   - [ ] 切 token（regular 200→100；TMA 47→0）。
   - [ ] regular→16B；TMA→按 CHUNK 展开 prefetch/LD（组内 prefetch-all 再 LD-all）。
   - [ ] 两通道按 grid k-路归并。
   - [ ] 写 `payload.bin`（Header+records），打印 `n_records / bytes / addr_min/max / 各类计数`。
2. **校验**：
   - [ ] 随机抽若干记录，反解 addr/bytes/rw/type，核对与原 trace 一致（regular 对 size；TMA 对 nelem×itemsize/块切分）。
   - [ ] `prefetch` 与 `LD` 数量成对（每块 1:1）；整 tile 的 prefetch 组在 LD 组之前。
   - [ ] Header `n_records` 与文件大小 = Header + n_records×16 一致。
3. **FPGA 加载**：PCIe 写入 DRAM 基址 B；读 Header；配置生成器。
4. **回放与统计**：DMA 读 → 生成请求 → HBM FPGA；采集带宽/延迟/命中；与目标对比。
5. **扩展**：单 token 验证后，扩到一个 prompt 的 19 token / 全 57 token（用 segment 目录分段）。

---

## 12. 待定/可调参数
- CHUNK：128B 或 256B（默认 128B；256B 条数减半、块更大）。
- 记录宽度：16B（默认）或 8B 位打包。
- TMA 展开顺序：prefetch-all-then-LD（默认）或 pipeline。
- 是否对 regular 做"active-lane 展开"（默认否）。
- 是否保存 layer/grid 调试字段（默认不存；如需调试可加扩展 Header/旁路表）。

---

## 13. Host FPGA 设计规划

### 13.1 总体职责
host FPGA = **payload 仓库 + 回放引擎**：从 PC 接收 payload 存入板载 DRAM；读 Header 配置；DMA 流式读 16B 记录 → 解析 → 生成对 HBM FPGA 的请求（LD/ST/PREFETCH）；credit 反压 + 可选节流；统计。架构图见 `payload/host_fpga_arch.png`。

### 13.2 模块划分
| 模块 | 职责 | 实现建议 |
|---|---|---|
| PCIe IP | 加载 payload 到 DRAM | XDMA/QDMA |
| AXI Interconnect | 片内互连 | AXI4 / AXI4-Lite |
| Memory Controller | 驱动 512GB DRAM | MIG/DDRIO |
| Board DRAM | 存 Header+16B records | DDR4/HBM |
| Control/Config | 读 Header、配置、start/stop、状态 | Zynq PS / MicroBlaze / FSM + 寄存器 |
| Payload DMA Reader | 从 DRAM 突发读记录（多 outstanding） | AXI Read Master / AXI Datamover |
| Ping-Pong FIFO | 双缓冲/多队列、跨时钟域 | BRAM/URAM + async FIFO |
| Record Parser | 16B/8B 解包、addr_base 还原 | 流水组合 |
| Request Generator | LD/ST/PREFETCH 生成、prefetch/LD 组调度、tag、拆 burst | RTL 状态机 |
| Credit/Pacing | 反压 credit + 目标带宽节流 | RTL（token bucket） |
| Cmd Interface | 对 HBM FPGA 发命令 | AXI-Stream/命令 FIFO（或 AXI4 Master） |
| Perf Counters | 带宽/延迟/命中/记录计数 | AXI-Lite 可读 |

### 13.3 关键设计点
1. **prefetch/LD 调度**：一条 TMA 展开成若干块；同 tile **先发完全部 PREFETCH 再发 LD**（或流水：prefetch 下一块 + LD 当前块）；用 **tag/依赖表**保证 LD 在该块 prefetch 完成后放行。禁止 prefetch A/LD A 紧邻。
2. **缓冲**：DMA 读 256/512B=16/32 条 → 双缓冲 FIFO；多队列并行；PCIe/DRAM 时钟 vs 请求时钟用 async FIFO。
3. **流控**：HBM FPGA 慢时 credit 反压；必须有，否则 FIFO 溢出丢请求。
4. **Pacing**：按目标带宽（NPU↔HBM 200GB/s、NAND↔HBM 320GB/s）用 token-bucket 注入。
5. **顺序**：payload 记录顺序 = 下发顺序；同 tile 组内保序；tag 追踪完成。
6. **错误处理**：Header 校验失败、记录越界、credit 超时、FIFO 溢出 → 停止并置错误位。

### 13.4 命令接口细化（对 HBM FPGA）
**命令数据位宽**（一 beat = 一条命令）：
```
{ op[2], rw[1], addr[64], bytes[32], tag[16] }
  = 2+1+64+32+16 = 115 bit（数据位）
```
- **valid / ready 是 AXI-Stream 握手信号，不计入数据位**；所以"HBM FPGA 收到的命令数据"是 **115 bit**，**建议按 128-bit 对齐打包**（高 13 bit 预留/置 0）。
- 128-bit 命令字布局建议：
```
[1:0]   op        // 00=LD,01=ST,10=PREFETCH
[2]     rw        // 0=read,1=write
[66:3]  addr      // 64b
[98:67] bytes     // 32b
[114:99] tag      // 16b
[127:115] reserved
```
- **一条命令 = 一个 beat**：`TVALID/TREADY` 握手，**每个 beat 置 `TLAST=1`**（或用 `TUSER[0]` 作 SOP）→ 接收端**每个 beat 就是一条完整命令**，不存在"命令起止"歧义。
- **AXI-Stream 的 ID**：AXI4-Stream 有**可选**的 `TID`（stream id）/`TDEST`；固定单流可不接。若要多 lane/多队列并发，可用 `TID`（或每条 lane 一个独立 stream）区分来源。
- **命令内部的匹配 ID** 用 `tag`（16 bit，对应最多 65536 个 outstanding），host 侧维护 `tag→{type,bytes,期望完成}` 表。

**关于"AXI-Stream 没有 id 怎么匹配/切割"**：
- 切割：**定长 128-bit、一 beat 一条命令**（TLAST=1），无需再靠 ID 切分；若要支持变长命令，用 `TLAST` 定界 + 命令头带长度。
- 匹配：**用命令里的 `tag` 作为事务 ID**（不是靠 AXI-Stream 的 ID）；TID 只用于区分"多条并行命令流"的来源。

### 13.5 应答/完成接口（HBM FPGA → host）
- **完成/状态应答（推荐必有）**：
```
{ valid, tag[16], status[2](done/error/busy?), type[2], err[?] }
```
  - host 用 `tag` 把应答与请求匹配，回收 outstanding、更新统计。
- **credit 返还（流控）**：`{credit_valid, class(按 op/类型), credit_count}`，host 据此补充可用额度。
- **读数据返回（仅当需要功能正确/回填数据时）**：单独一条 `{valid, tag[16], data[?], last}` 通道；`tag` 对齐请求。纯性能/流量仿真可**不需要数据回传**，只要完成/credit。

### 13.6 吞吐/资源预算（关键）
以"单 token 展开（TMA 128B）≈1.365 亿条 16B 记录"为例：
- DRAM 读取 ≈ 2.18GB；若**实时 52ms** → 需 ≈42GB/s（约 3 个 512bit@300MHz 读端口）。
- 记录/请求速率 ≈ 2.6G/s（实时）→ 单 lane 0.25G/s 远不够；regular 就有 ~0.71 亿条，是速率主因。
- 结论/选项：①接受**非实时**仿真（按 cycle 归一，最常用）；②并行 4–8 lane + 多 AXI 端口；③粗化 TMA 块（256/512B/1KB）；④按目标带宽 pacing（DUT 吃得下才有效）。
- 建议先按"离线非实时、1–2 lane"验证功能，再按需扩 lane/端口。

### 13.7 IP 与资源
- PCIe：XDMA/QDMA；DRAM：MIG/DDRIO；读：AXI Datamover 或自定义 AXI Read Master；CDC：async FIFO；控制：Zynq PS/MicroBlaze 或 FSM。
- 资源：DMA+多 FIFO+Parser+ReqGen 主要占 LUT/BRAM/URAM；多 lane 线性增长；DRAM 控制器占固定 IO/时钟。

### 13.8 分阶段 Bring-up
- P0：PC→PCIe→DRAM 加载；读 Header；CRC 回读校验。
- P1：DMA 读 DRAM→FIFO→Parser，仅计数，测 DRAM 读带宽/记录速率。
- P2：ReqGen 只处理 regular LD/ST → CmdIF→HBM FPGA；加 credit 反压；验证顺序/流控/应答匹配。
- P3：加 TMA 展开 prefetch/LD 与依赖调度，验证 tag/依赖。
- P4：加 pacing、Perf、多段（多 token）。
- P5：优化多 lane/多队列、8B 打包、CDC、错误恢复。

### 13.9 风险清单
- 记录速率 vs 目标带宽不匹配（先定"是否实时"）。
- regular 首 lane 采样导致流量偏小/空间不全（是否展开）。
- TMA stride 近似导致地址偏差（补 stride 或容忍）。
- 缺 credit/流控 → 丢请求、仿真失真。
- DRAM 读带宽不足 → 饿死请求流。
- 多时钟/复位：PCIe/AXI/请求/统计需 CDC 与复位序列。

### 13.10 默认参数（先跑通）
记录 16B；CHUNK=256B；prefetch 顺序=先整 tile 预取后 LD；单 lane、离线非实时；DRAM 双缓冲；credit 反压开；pacing 关；Perf 开。

---

## 14. 接口定义表（命令 / 应答 / credit / 控制寄存器）

### 14.1 命令字（AXI-Stream TDATA，128-bit，一 beat 一条命令，TLAST=1）
| Bits | 字段 | 宽度 | 说明 |
|---|---|---|---|
| [1:0] | `op` | 2 | `00`=LD, `01`=ST, `10`=PREFETCH |
| [2] | `rw` | 1 | 0=读, 1=写（PREFETCH 恒 0） |
| [66:3] | `addr` | 64 | 起始地址（VA） |
| [98:67] | `bytes` | 32 | 本次字节数 |
| [114:99] | `tag` | 16 | 事务 ID（host 维护 outstanding 表） |
| [127:115] | reserved | 13 | 置 0 |
- 握手：`TVALID/TREADY`；**一 beat = 一条命令**；`TLAST=1`。可选 `TID` 区分多流来源（非必需）。

### 14.2 完成/应答字（HBM FPGA → host，AXI-Stream，32-bit，一 beat 一条应答，TLAST=1）
| Bits | 字段 | 宽度 | 说明 |
|---|---|---|---|
| [15:0] | `tag` | 16 | 与请求 `tag` 匹配 |
| [17:16] | `status` | 2 | `00`=done, `01`=error, `10`=busy/later, `11`=reserved |
| [19:18] | `type` | 2 | 回显 op（LD/ST/PREFETCH） |
| [27:20] | `err` | 8 | 错误码（0=ok；如 fifo_ovf/addr_oob/op_invalid/timeout） |
| [31:28] | reserved | 4 | 置 0 |
- 握手：`TVALID/TREADY`；`TLAST=1`；host 按 `tag` 回收 outstanding、更新统计。

### 14.3 Credit 返还字（HBM FPGA → host，AXI-Stream，32-bit）
| Bits | 字段 | 宽度 | 说明 |
|---|---|---|---|
| [15:0] | `credit_count` | 16 | 返还的额度数 |
| [18:16] | `class` | 3 | 0=LD,1=ST,2=PREFETCH,其余预留 |
| [31:19] | reserved | 13 | 置 0 |
- 握手：`TVALID/TREADY`。host 收到后给对应 class 补额度。

### 14.4 读数据字（可选；仅需功能回填时，AXI-Stream，256-bit）
| Bits | 字段 | 宽度 | 说明 |
|---|---|---|---|
| [15:0] | `tag` | 16 | 匹配请求 |
| [255:16] | `data` | 240 | 读数据（可改 128/512 位） |
| 旁带 | `TLAST` | 1 | 该请求最后一 beat 置 1 |
- 纯性能/流量仿真可**不需要**此通道，只回 14.2 完成 + 14.3 credit。

### 14.5 控制/状态寄存器映射（AXI4-Lite，32-bit 每项；64-bit 拆 LO/HI）
| 偏移 | 名称 | 访问 | 说明 |
|---|---|---|---|
| 0x000 | `CONTROL` | RW | bit0 start, bit1 stop, bit2 reset, bit3 pace_en, bit4 mode8bit |
| 0x004 | `STATUS` | RO | bit0 busy, bit1 done, bit2 error, bit3 fifo_ovf, bit4 credit_timeout |
| 0x008 | `PAYLOAD_BASE_LO` | RW | payload 在 DRAM 的基址（低 32） |
| 0x00C | `PAYLOAD_BASE_HI` | RW | 基址高 32 |
| 0x010 | `N_RECORDS_LO` | RW | 记录总数（低 32） |
| 0x014 | `N_RECORDS_HI` | RW | 记录总数（高 32） |
| 0x018 | `RECORD_SIZE` | RW | 16 或 8 |
| 0x01C | `CHUNK_BYTES` | RW | TMA 展开粒度（128/256） |
| 0x020 | `ADDR_BASE_LO` | RW | 地址基准（低 32） |
| 0x024 | `ADDR_BASE_HI` | RW | 地址基准（高 32） |
| 0x028 | `PACE_BW` | RW | 目标带宽（单位 MB/s，0=不限速） |
| 0x02C | `OUTSTANDING_LIMIT` | RW | 在途请求上限（见 §14.6） |
| 0x030 | `STAT_BYTES_LO` | RO | 已下发字节（低 32） |
| 0x034 | `STAT_BYTES_HI` | RO | 已下发字节（高 32） |
| 0x038 | `STAT_REQS_LO` | RO | 已发请求数（低 32） |
| 0x03C | `STAT_REQS_HI` | RO | 已发请求数（高 32） |
| 0x040 | `STAT_ERR` | RO | 错误码/计数 |
| 0x044 | `STAT_ACKS` | RO | 已收完成数 |
| 0x048 | `AXI_TIMEOUT` | RW | 超时阈值（cycles） |

### 14.6 在途请求（outstanding）与握手
- 可用 `tag[16]` 支持最多 65536 个在途；实际 `OUTSTANDING_LIMIT` 按 **Little 定律** 估：`O ≈ 请求率 × 平均处理延迟`。
  - 例：1.5G req/s × 200ns ≈ 300 → 取 256/512。
  - 先保守取 **64/128**，按实测延迟调大。
- AXI-Stream 规则：`TVALID` 一旦拉高，`TDATA/TLAST` 必须保持稳定直到 `TREADY`；**一个 beat 在握手沿一次性被接收**，接收端不会"切到命令中间"。

---

## 15. 顺序控制：BARRIER 记录与 host 状态机

### 15.1 需求
同一层内存在强顺序：**先完成"专家路由"相关访存（router gate / topk / 前缀和等）的下发与 HBM 应答，才能下发该层 MoE 专家的读取（PREFETCH + LD）**。用 payload 中的 **BARRIER** 记录 + host 端"排空等待"实现。

### 15.2 BARRIER 记录定义（扩展 type）
| type | 含义 |
|---|---|
| 0 | LD/ST |
| 1 | PREFETCH |
| **2** | **BARRIER**（闩锁：等待此前已下发命令全部 ack 后再继续） |
- BARRIER 记录：`bytes=0, addr=0`（保留字段可放 group_id，见 15.5）。
- 可选：`addr` 低 16 位放 `group_id`，用于"按组 drain"。

### 15.3 转换时插入位置
每一层：
```
[... attention 相关命令 ...]              ← 与路由无关，可早发
[路由命令: router gate/topk/prefix-sum]   ← 专家路由访存
<<< BARRIER >>>
[MoE 专家: PREFETCH 组 + LD 组]            ← 必须等路由 ack 后
```
- 转换脚本（有 opcode/kernel 语义）负责**固化**这个边界（payload 已不含 layer/grid）。
- attention 参数确定、与路由无关，可放在 BARRIER **之前**，不被阻塞。

### 15.4 host 端状态机
状态：`IDLE → FETCH → PARSE/ISSUE → (遇BARRIER) BARRIER_DRAIN → 继续`。
维护：
- `outstanding_global`：已发未 ack 条数；
- `credit[class]`（LD/ST/PREFETCH）：流控额度（与 ack 独立）；
- `tag` 分配器 + `tag→{type,bytes}` 表（ack 匹配）；
- 可选 `outstanding_group[g]` / ack 位图（按组 drain）。

流程（伪代码）：
```
on reset: outstanding=0; credit=init; tag=0
loop:
  rec = fetch_next()
  if rec.type == BARRIER:
      draining = true
      while outstanding_global > 0: wait_ack()      // 或按 group
      draining = false
      continue
  if draining: wait
  if credit[rec.class] == 0 or !TREADY: wait
  send cmd(tag,type,addr,bytes); outstanding_global++; outstanding_group++; tag=(tag+1)%65536
  credit[rec.class]--

on ack {tag,status}:
  t = tag_table.pop(tag); outstanding_global--; outstanding_group[t.group]--
  if status==error: set STAT_ERR
  // credit 退回由单独 credit 通道处理（或 ack 同时退）
on credit {class,count}: credit[class]+=count
```

### 15.5 两种 drain 粒度
- **全局 drain（先做，最简单）**：BARRIER 时 `while outstanding_global>0`。实现只一个计数器归零判断；代价是每层一次"排空气泡"（路由命令少，影响有限）。
- **按组 drain（更优）**：命令带 `group_id`；BARRIER 带目标 group；`while outstanding_group[g]>0`。允许 attention/其它独立流跨 BARRIER 继续，流水更好；实现需按组计数/位图。

### 15.6 与 credit / TREADY 的关系
- **BARRIER 等 ack（事务完成），不等 credit（额度）**；三者职责不同：
  - TREADY：这一拍能否发；
  - credit：该类还能有几条在途；
  - BARRIER：强顺序闩锁（前序全部完成才继续）。
- `STATUS`/`AXI_TIMEOUT`：防止 ack 丢失导致永久等待；超时置错误/重试。

### 15.7 代价与注意
1. 强顺序会**缩小专家预取窗口**：专家 prefetch 只能在"路由 ack 后"开始，对应之前分析的 **W2（路由完成→MoE 开始）**；需确认 W2 足够放下该层专家并集（batch=1 粗估 W2≈0.5–0.6ms，128/256B 切块预取≈0.4ms，紧但可行；大 batch/大块需复核）。
2. **不要**把 attention 预取也卡在路由后（它不依赖路由）。
3. ack 必须可靠：配合超时/重试/错误位，避免 BARRIER 永久等待。
4. 组内仍有"专家先 PREFETCH 全部、再 LD 全部（或流水）"的规则，与 BARRIER 叠加，形成完整顺序：**路由完成 → 专家预取 → 专家读**。
