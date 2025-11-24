### 竞赛任务：6G/B6G 内生AI "控制语义"系统设计
#### 数据集下载
+ [百度云B6G-SemanticControl-数据集](https://pan.baidu.com/s/1KAUA0icjfUMqb4SmVtCohA?pwd=abel)

#### **1. 核心目标 (Core Objective)**

设计一个端到端的、基于AI的无线通信系统，该系统包含三个协同工作的核心模块：
1.  **基站发射机 (Base Station Transmitter): `ftx`**
2.  **终端接收机 (Terminal Receiver): `frx`**
3.  **终端编码器 (Terminal Encoder): `fenc`**

最终目标是**最大化在不同信道条件下正确传输的数据比特数** (`Bc`)。

---

#### **2. 系统工作流程 (System Workflow)**

整个通信过程分为三个关键链路：

1.  **上行控制链路 (Uplink Control - Feedback):**
    *   终端通过 `fenc` 模块分析当前的下行信道状态 `H` 和信噪比 `snrdl`。
    *   `fenc` 生成一个压缩后的控制信号 `U`。
    *   `U` 经过一个有噪声的上行信道后，被基站接收为 `I`。
    *   **目的**: 将关键的信道信息反馈给基站，以便基站调整其发送策略。

2.  **下行数据链路 (Downlink Data - Transmission):**
    *   基站的 `ftx` 模块接收到上行反馈 `I`。
    *   `ftx` 根据 `I` 和 `snrdl`，决定如何处理要发送的原始数据 `bdata`，生成发送信号 `X`。
    *   `X` 经过一个有噪声的下行信道后，被终端接收为 `Y`。
    *   **目的**: 高效、可靠地传输用户数据。

3.  **下行控制链路 (Downlink Control - Coordination):**
    *   在 `ftx` 处理数据的同时，它还会生成 `K` 比特的下行控制信息 `bctrl`。
    *   `bctrl` 无损地传输给终端。
    *   **目的**: 告知接收机 `frx` 当前发射机 `ftx` 采用了何种传输策略，以确保收发两端正确同步。

---

#### **3. Agent需要设计的模块 (Modules to Design)**

你需要提供以下三个函数的具体实现：

*   **`fenc(H, snrdl) -> U`**
    *   **输入:**
        *   `H` (下行信道矩阵): `Complex[Nrx, Ntx, Tdl, Sdl]`
        *   `snrdl` (下行信噪比): `Float`
    *   **输出:**
        *   `U` (上行控制信号): `Complex[Tul, Sul]`

*   **`ftx(bdata, I, snrdl) -> (bctrl, X)`**
    *   **输入:**
        *   `bdata` (待传输数据): `Binary[Bmax]`
        *   `I` (上行控制信息): `Complex[Tul, Sul]`
        *   `snrdl` (下行信噪比): `Float`
    *   **输出:**
        *   `bctrl` (下行控制比特): `Binary[K]`
        *   `X` (下行数据信号): `Complex[Ntx, Tdl, Sdl]`

*   **`frx(Y, H, bctrl, snrdl) -> cdata`**
    *   **输入:**
        *   `Y` (下行接收信号): `Complex[Nrx, Tdl, Sdl]`
        *   `H` (下行信道矩阵): `Complex[Nrx, Ntx, Tdl, Sdl]`
        *   `bctrl` (下行控制比特): `Binary[K]`
        *   `snrdl` (下行信噪比): `Float`
    *   **输出:**
        *   `cdata` (恢复数据的对数似然比): `Float[B]` (其中 `B <= Bmax`)

---

#### **4. 关键参数与约束 (Key Parameters & Constraints)**

| 参数 (Parameter) | 符号 (Symbol) | 数值 (Value) | 描述 (Description) |
| :--- | :--- | :--- | :--- |
| 下行数据子载波数 | `Sdl` | 144 | Downlink Data Subcarriers |
| 下行数据符号数 | `Tdl` | 1 | Downlink Data OFDM Symbols |
| 下行发送天线数 | `Ntx` | 32 | Downlink Tx Antennas |
| 下行接收天线数 | `Nrx` | 4 | Downlink Rx Antennas |
| 下行控制比特数 | `K` | 5 | Downlink Control Bits |
| 最大传输比特数 | `Bmax` | 4608 | Max Downlink Data Bits |
| 下行信噪比范围 | `snrdl` | -20 ~ 20 dB | Downlink SNR Range |
| 上行控制子载波数 | `Sul` | 96 | Uplink Control Subcarriers |
| 上行控制符号数 | `Tul` | 1 | Uplink Control OFDM Symbols |
| 上行信噪比范围 | `snrul` | -20 ~ 0 dB | Uplink SNR Range |

---

#### **5. 核心设计理念："控制语义" (Core Design Concept: "Semantic Control")**

本赛题的重点是**自适应传输**。你不应该设计一个在所有条件下都一成不变的系统。相反，系统应能根据信道质量 (`H`, `snrdl`) 动态调整其行为。

*   **"素材" (Transmission Scheme) 的概念:**
    可以将一套相互匹配的 `ftx`, `frx`, `fenc` 实现视为一个“素材”或“传输方案”。一个方案可能在低信噪比下表现优异，而另一个方案可能在高信噪比下能传输更多数据。

*   **控制链路的作用:**
    *   **上行控制信息 `I`**: 这是实现自适应的关键。`fenc` 不必反馈完整的信道矩阵 `H`，而是可以提取并压缩最关键的特征（如奇异向量、信道秩等），`ftx` 利用这些信息来选择最佳的传输策略（例如，选择预编码矩阵、决定传输多少数据流）。
    *   **下行控制信息 `bctrl`**: 这是一个同步信号。`ftx` 通过 `bctrl` 告诉 `frx` 它当前使用了哪个“素材”或配置（例如，“我正在使用QAM16调制并传输2个数据流”）。`K=5` 意味着你最多可以定义 `2^5 = 32` 种不同的收发模式。

*   **动态传输比特数 `B`:**
    系统应能根据信道条件调整实际传输的比特数 `B` (其中 `B <= Bmax`)。
    *   **信道好 (高 `snrdl`)**: 尝试传输更多的比特 (`B` 接近 `Bmax`)。
    *   **信道差 (低 `snrdl`)**: 减少传输的比特数 (`B` 远小于 `Bmax`)，以保证传输的准确性。

**简而言之，你的任务是设计一个智能系统，它能通过 `fenc` 感知环境，通过 `ftx` 决策和行动，并通过 `bctrl` 在收发端之间进行协调，最终实现在任何给定条件下最大化有效数据吞吐量。**
