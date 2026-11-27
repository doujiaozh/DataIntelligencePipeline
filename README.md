# 数据智能流水线

将 RISC-V-Emu、MiniDB、TinyGPT-C 三个独立项目接通为一条可验证的数据智能流水线：提示词从 MiniDB 读出，送入 TinyGPT-C 推理，生成结果写回 MiniDB 的新键，再由运行在 RISC-V 模拟器中的 C 程序通过新增的主机系统调用读取并打印。

## 架构

```text
+---------------------+     db_get      +----------------------+
|      MiniDB         |<----------------|                      |
| pipeline:prompt     |                 |   pipeline bridge    |
|                     |     db_put      |   (C++ 主控中心)     |
| pipeline:ai_result  |<----------------|                      |
| pipeline:ai_meta    |                 |                      |
+---------------------+                 +----------+-----------+
                                                   |
                                                   | C API
                                                   v
                                        +----------------------+
                                        |      TinyGPT-C       |
                                        | distilgpt2 推理      |
                                        +----------------------+

+---------------------+   ECALL 1024    +----------------------+
|  RV32I guest C      |---------------->| RISC-V-Emu + hostdb  |
|  read_db.bin        |   key/value     | 4 MiB flat memory    |
+---------------------+                 +----------+-----------+
                                                   |
                                                   | db_get
                                                   v
                                        +----------------------+
                                        |      MiniDB          |
                                        | pipeline:ai_result   |
                                        +----------------------+
```

桥接层本身不通过命令行传递提示词，而是直接调用 TinyGPT-C 的 C API，因此提示词以内存缓冲区传递，不受 shell 引号和长度限制。TinyGPT-C 的生成结果先写入 MiniDB 并回读校验，然后关闭数据库，再启动独立进程的 RISC-V 模拟器。模拟器内的 guest 程序使用新增的 ECALL 1024 打开同一个 MiniDB 路径读取结果键。这样，最终数据来自模拟器进程内的 MiniDB 读取，而不是桥接层的转发。

## 三个既有项目的接入点

| 项目 | 接入方式 | 新增内容 |
| --- | --- | --- |
| MiniDB | C API 静态库，桥接层与模拟器双方链接 | 无源码改动 |
| TinyGPT-C | 直接调用 tgpt_tokenizer_load、tgpt_load_model、tgpt_forward、tgpt_sample、tgpt_decode | 无源码改动 |
| RISC-V-Emu | 新增主机数据库读取系统调用 | include/hostdb.h、src/hostdb.c、src/cpu.c 的 case 1024 |

MiniDB 的数据库目录由环境变量 MINIDB_PATH 指定，模拟器内的 hostdb.c 在第一次调用时打开数据库，之后复用句柄。桥接层在启动模拟器之前设置该变量为数据库的绝对路径，并设置 _putenv_s，保证子进程继承。

### ECALL 1024 ABI

| 寄存器 | 含义 |
| --- | --- |
| a7 | 1024 |
| a0 | 键的 guest 虚拟地址 |
| a1 | 键长度，1 到 255 |
| a2 | 值的目标 guest 地址 |
| a3 | 目标容量，1 到 4096 |
| 返回 a0 | 非负为值长度；-1 主机错误；-2 键不存在；-3 参数或容量错误 |

系统调用把值复制进 guest 内存后返回，不向 guest 暴露主机指针。guest 侧通过内联汇编执行 ecall，打印结果前后使用 AI_RESULT_BEGIN 与 AI_RESULT_END 标记，便于桥接层和验证脚本做字节级比对。

## 目录结构

```text
DataIntelligencePipeline/
  components/
    minidb/
    tinygpt-c/
    riscv-emu/
  guest/
    read_db.c
    link.ld
  pipeline/
    bridge.cpp
  scripts/
    build.ps1
    run.ps1
    verify.py
  data/
  build/
  README.md
```

components 下是三个项目的源码快照。build 与 data 下的生成物不提交。

## 构建依赖

- Windows 7 SP1 x64 或更高版本
- MinGW-w64 GCC 8.1 或更高版本，提供 gcc、g++、ar
- RISC-V 交叉 GCC 14.2，可执行文件前缀 riscv32-unknown-elf，提供 gcc 与 objcopy
- distilgpt2 转换后的 model.bin，约 327 MB，放置在 components/tinygpt-c/assets/model.bin

本机工具链位置：D:\Code\.toolchains\riscv32\mingw64\bin。构建脚本优先读取 RISCV_TOOLCHAIN_BIN，否则探测该目录、C:\msys64\mingw64\bin、C:\riscv\bin。模型权重不进入版本库。

## 构建与运行

```powershell
pwsh -NoProfile -File scripts\build.ps1
pwsh -NoProfile -File scripts\run.ps1
```

或直接运行桥接层：

```powershell
build\pipeline\bridge.exe
```

可调环境变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| PIPELINE_DB | data/minidb | 数据库目录 |
| PIPELINE_ASSETS | components/tinygpt-c/assets | 模型与词表目录 |
| PIPELINE_TOKENS | 24 | 生成 token 数 |
| PIPELINE_PROMPT | The future of artificial intelligence is | 首次运行写入的提示词 |
| PIPELINE_EXPORT | data/ai_result.bin | 结果的二进制导出 |
| PIPELINE_EMU | build/riscv-emu/rv32emu.exe | 模拟器路径 |
| PIPELINE_GUEST | build/guest/read_db.bin | guest 程序路径 |
| MINIDB_PATH | data/minidb | 模拟器内数据库路径，由桥接层设置 |

## 验证

```powershell
python scripts\verify.py
```

脚本依次执行构建、两次完整流水线、MiniDB 持久化检查、以及独立启动模拟器读取数据库。guest 输出与 MiniDB 导出文件做逐字节比对。

当前验证结果：

```text
[PASS] build
[PASS] pipeline_run
[PASS] deterministic_output bytes=125
[PASS] stored_prompt_read
[PASS] db_export_match fnv1a=b475b9740a97810d bytes=125
[PASS] minidb_persisted manifest=MANIFEST
[PASS] guest_markers
[PASS] riscv_guest_match fnv1a=b475b9740a97810d bytes=125
[PASS] guest_exit_code exit=0
PIPELINE_VERIFICATION=PASS
payload_sha256=aa73b011f624d0bf9d4fdba99a351a138892f47dcb90688028d4a44703929812
payload_fnv1a=b475b9740a97810d
payload_bytes=125
```

一次完整流水线的关键输出：

```text
STAGE=1 STATUS=OK PROMPT_KEY=pipeline:prompt SOURCE=stored
STAGE=2 STATUS=OK ENGINE=TinyGPT-C TOKENS=24 BYTES=125
STAGE=3 STATUS=OK KEY=pipeline:ai_result BYTES=125 VERIFIED=yes
STAGE=4 STATUS=OK EXIT_CODE=0 BYTES=125 MATCH=yes
PIPELINE=COMPLETE
```

生成文本：

```text
 now in the hands of the AI. The next generation of artificial intelligence will likely need to be developed in the fields of
```

该文本以空格开头，原因是 GPT-2 的 BPE 解码直接拼接 token 字节，桥接层不做任何裁剪，以保证 MiniDB 中的内容与 TinyGPT-C 解码缓冲逐字节一致。

## 数据契约

| 键 | 写入方 | 读取方 | 内容 |
| --- | --- | --- | --- |
| pipeline:prompt | 首次运行的桥接层 | 桥接层 | 提示词 UTF-8 文本 |
| pipeline:ai_result | 桥接层 | RISC-V guest、验证脚本 | TinyGPT-C 生成文本 |
| pipeline:ai_meta | 桥接层 | 运维检查 | token 数、字节数、FNV-1a 校验值 |

MiniDB 的 sync_on_write 在桥接层打开，写入后 db_flush 并 db_close，guest 读取的是已持久化的数据库。

## 零注释与零 Emoji

本仓库中所有新编写的集成代码、脚本与链接脚本均不含单行注释、多行注释或文档注释，也不含 Emoji。三个既有组件按原样纳入，其原始源码中的既有说明文本与注释保持上游原状，未做删改。README 属于文档，不计入代码。

## Git

远程仓库：https://github.com/doujiaozh/DataIntelligencePipeline
