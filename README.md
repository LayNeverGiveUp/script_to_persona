# Persona Generator

一个用于自动生成 AI 陪伴角色 Persona Context JSON 的小工具。

支持两种输入：

- `script`: 输入完整剧本和目标角色名，工具会先分块分析剧本，再合成该角色的 Persona。
- `profile`: 输入已有但结构不标准的人设文档，工具会改写为标准 Persona Context。

目标输出结构参考 `Persona Context.pdf`，顶层包含：

```text
meta
character_core
speaking_style
relationship_state
user_context
shared_memory
current_scene
behavior_policy
safety_boundary
response_instruction
runtime_assembly_policy
```

## 安装

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export SILICONFLOW_API_KEY="your_siliconflow_api_key"
export OPENAI_BASE_URL="https://api.siliconflow.cn/v1"
```

默认模型使用硅基流动上的 DeepSeek V4 Flash：

```bash
export PERSONA_MODEL="deepseek-ai/DeepSeek-V4-Flash"
```

PDF/图片人设的多模态抽取默认使用硅基流动上的 DeepSeek-OCR：

```bash
export VISION_MODEL="deepseek-ai/DeepSeek-OCR"
```

## 从剧本生成指定角色 Persona

默认用法：

```bash
python persona_gen.py script \
  --character "桑延" \
  --input ./难哄.txt
```

最终结果会写到 `outputs/`，例如 `outputs/char_桑延_001.json`。默认不会在项目根目录留下中间文件。

长剧本会按 `--max-chars-per-call` 分块，默认每块 18000 字符。分块策略会优先保留段落边界，只有超长段落才会继续按句子或字符拆分。

每块先抽取目标角色证据，再按原始分块顺序合成最终 Persona。默认 `--synthesis-mode local`，即模型只负责分块抽取，最终标准 Persona 结构由本地代码组装，稳定性更高。

`--concurrency` 控制并发分析分块，默认 4。中间分块缓存默认使用临时目录，成功后自动清理。

指定最终输出目录：

```bash
python persona_gen.py script \
  --character "桑延" \
  --input ./难哄.txt \
  --output-dir ./outputs
```

指定最终输出文件：

```bash
python persona_gen.py script \
  --character "桑延" \
  --input ./难哄.txt \
  --output ./outputs/sangyan_persona.json
```

如果需要断点续跑，显式指定 `--cache-dir`：

```bash
python persona_gen.py script \
  --character "桑延" \
  --input ./难哄.txt \
  --output-dir ./outputs \
  --cache-dir ./work/cache_sangyan \
  --concurrency 4
```

`--cache-dir` 会保留每个分块的抽取结果。任务中断后，用同一个命令重跑，会复用已完成的 chunk。

默认不会写出 usage 文件，只在终端打印 token 和费用估算。需要保存报告时，传 `--usage-report`。

```bash
python persona_gen.py script \
  --character "桑延" \
  --input ./难哄.txt \
  --usage-report ./outputs/sangyan_usage.json
```

如果硅基流动价格和默认配置不同，可以手动指定：

```bash
python persona_gen.py script \
  --character "桑延" \
  --input ./难哄.txt \
  --input-price-per-m 0.27 \
  --output-price-per-m 1.10
```

只跑前几个分块检查效果：

```bash
python persona_gen.py script \
  --character "桑延" \
  --input ./难哄.txt \
  --limit-chunks 3 \
  --output ./outputs/sangyan_3chunks.json
```

## 从已有非标准人设文档生成

```bash
python persona_gen.py profile \
  --input ./profile.txt \
  --character "林澈"
```

如果文档只有一个角色，`--character` 可以不传。默认输出同样写到 `outputs/`。

## 从 PDF/图片人设文档生成

PDF 会先本地抽取文本；如果传 `--multimodal auto`，工具会自动补充视觉/OCR 抽取。

```bash
python persona_gen.py \
  --multimodal auto \
  profile \
  --input ./xiaobao.pdf \
  --character "小爆"
```

当前 `auto` 策略：

- PDF 有可抽取文本时，文本直接用于人设证据抽取。
- 如果使用 `DeepSeek-OCR` 作为 `VISION_MODEL`，会把 PDF 作为多模态输入交给视觉/OCR 模型补充证据。
- 如果换成普通 VL 模型，会优先抽取 PDF 内嵌图片；文本很少时再渲染页面图。
- 中间图片和临时文件默认自动清理，最终只保留 `outputs/` 下的 persona JSON。

如果要换视觉模型：

```bash
export VISION_MODEL="Qwen/Qwen3-VL-32B-Instruct"
```

## 调试 Prompt

不调用模型，只查看最终合成提示词：

```bash
python persona_gen.py profile \
  --input ./profile.txt \
  --print-final-prompt
```

## 设计要点

- 安全边界始终高于人设表达：`Safety Boundary > Behavior Policy > Relationship State > Speaking Style > Character Core`。
- 剧本模式不会直接把整本剧本塞进最终生成步骤，而是先抽取和目标角色有关的证据，降低长文本丢信息的概率。
- 生成结果会校验标准顶层字段是否齐全；如果模型漏字段，CLI 会报错，便于后续加入重试逻辑。
