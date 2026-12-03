import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.sans-serif"]=["Noto Sans CJK SC","WenQuanYi Micro Hei"]; plt.rcParams["axes.unicode_minus"]=False
fig,ax=plt.subplots(figsize=(14,15)); ax.set_xlim(0,14); ax.set_ylim(0,15.2); ax.axis('off')
C_DATA=(1.0,0.86,0.62); C_MEM=(0.75,0.92,0.78); C_CTL=(0.80,0.86,1.0); C_IF=(0.90,0.80,0.95); C_HBM=(0.95,0.75,0.75)
def box(x,y,w,h,text,fc,fs=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.03,rounding_size=0.12",fc=fc,ec="black",lw=1.1))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fs)
def arr(x1,y1,x2,y2,style="-|>",ls="-",color="black",lw=1.4,rad=0.0):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle=style,mutation_scale=14,lw=lw,ls=ls,color=color,
                                 connectionstyle=f"arc3,rad={rad}"))
cx=5.0; w=4.0
box(cx,13.9,w,0.8,"Host PC（主机）\n生成/加载 payload.bin",C_CTL)
box(cx,12.5,w,0.8,"PCIe IP（XDMA / QDMA）",C_IF)
box(cx,11.1,w,0.8,"AXI Interconnect",C_CTL)
box(cx,9.7,w,0.8,"Memory Controller（MIG/DDRIO）",C_MEM)
box(cx,8.3,w,0.8,"Board DRAM 512GB\n(Header + 16B records)",C_MEM,10)
box(cx,6.9,w,0.8,"Payload DMA Reader\n(AXI Read Master / Datamover, 多 outstanding)",C_DATA,9)
box(cx,5.5,w,0.8,"Ping-Pong FIFO（双缓冲/多队列）",C_DATA)
box(cx,4.1,w,0.8,"Record Parser\n(16B/8B 解包 + addr_base)",C_DATA,9)
box(cx,2.7,w,0.9,"Request Generator\ntype/rw/bytes/addr → 命令; prefetch/LD 组调度; tag",C_DATA,8.6)
box(cx,1.3,w,0.8,"Cmd Interface（AXI-Stream / 命令 FIFO）\n{valid,ready,op,addr,bytes,tag}",C_IF,8.6)
box(cx,-0.1,w,0.9,"HBM FPGA（模拟 HBM/NAND，处理 LD/ST/PREFETCH）",C_HBM,9)
for y1,y2 in [(13.9,13.3),(12.5,11.9),(11.1,10.5),(9.7,9.1),(8.3,7.7),(6.9,6.3),(5.5,4.9),(4.1,3.6),(2.7,2.1),(1.3,0.8)]:
    arr(cx+w/2,y1,cx+w/2,y2)
# Control/Config
box(0.2,5.2,3.0,2.2,"Control / Config\n(CPU 或 FSM)\n读Header、配DMA/解析/生成/节流",C_CTL,9)
for yy in (7.3,4.5,3.1,6.5):
    arr(3.2,yy,cx,yy if yy<8.3 else 8.3,ls=(0,(4,2)),color=(0.2,0.2,0.6),lw=1.0)
ax.text(3.25,7.55,"配置(虚)",fontsize=8,color=(0.2,0.2,0.6))
# Credit / Pacing
box(10.6,2.6,3.1,1.5,"Credit / Pacing\n流控反压 + 目标带宽节流\n(200/320 GB/s)",C_HBM,9)
arr(cx+w,0.35,12.15,2.6,rad=-0.25,color=(0.6,0.1,0.1))   # HBM -> credit
arr(12.15,4.1,cx+w,3.15,rad=0.25,color=(0.6,0.1,0.1))   # credit -> reqgen
ax.text(12.3,3.55,"credit/ready\n反压",fontsize=8,color=(0.6,0.1,0.1))
# Perf counters
box(10.6,0.9,3.1,1.1,"Perf Counters\n带宽/延迟/命中",C_MEM,9)
arr(cx+w,1.4,10.6,1.45,color=(0.1,0.5,0.2))
ax.text(11.0,0.55,"统计",fontsize=8,color=(0.1,0.5,0.2))
# 标注三条链
ax.text(9.15,13.15,"① 加载：PC→PCIe→MemCtl→DRAM",fontsize=9,color=(0.1,0.1,0.6))
ax.text(9.15,8.55,"② 读取：DRAM→DMA→FIFO→Parser",fontsize=9,color=(0.6,0.3,0.0))
ax.text(9.15,2.12,"③ 下发：ReqGen→CmdIF→HBM",fontsize=9,color=(0.6,0.1,0.1))
ax.set_title("Host FPGA 架构与 payload 回放数据流",fontsize=15,pad=8)
fig.savefig("host_fpga_arch.png",dpi=150,bbox_inches="tight",facecolor="white"); print("saved host_fpga_arch.png")
