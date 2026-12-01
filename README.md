# CLIP-based Class-Incremental Learning

CLIP 类增量学习的实验代码、原始结果和研究记录。整理日期：2026-12-01。

先读 [实验结果汇总](summary/RESULTS_OVERVIEW.md)，其中列出当前 final_v4 结果、验证集消融和已知限制。

## 目录

| 路径 | 内容 |
|---|---|
| `summary/` | 自动生成的结果索引、冻结选择后的主结果、验证集消融汇总 |
| `results/` | 原始 JSON、日志、任务列表、全部历史结果，未做删减 |
| `logs/` | 作业日志、运行记录 |
| `code/` | 特征提取、统计压缩、提示学习、回放与分析代码，包含历史版本 |
| `tap/`、`tap_local/` | TAP 参考实现、配置、元数据及本地适配 |
| `C3Box/` | C3Box 参考代码快照（原嵌套 Git 历史单独归档） |
| `models/` | 保留模型配置及 tokenizer，排除两个大型权重文件 |
| `figs/`、`proposal/` | 既有图表和提案资料 |
| `archive/` | 原始文件清单、哈希、排除原因、Release 附件清单和恢复说明 |

数据集 `data/` 按用户要求不上传。特征缓存保留在 [归档 Release](https://github.com/XHY2222/clip-based-cil/releases/tag/snapshot-20261201)，不随普通 `git clone` 下载。

## 结果与复现

```bash
python3 scripts/summarize_archive.py
```

以上命令仅用 Python 标准库读取既有结果并生成 `summary/`，不会训练、读取图像数据集或覆盖原始选择文件。索引中的早期准确率分数转换为百分比，保留原始文件引用；不同阶段和协议分开报告。

运行训练需要另外准备数据集、CLIP 权重、CUDA/PyTorch 等依赖。原代码保留服务器路径 `/user/xiaohuiyu/clip-based-cil`，例如 `code/common.py` 中的 `ROOT`；在其他位置运行前须调整路径。TAP 的依赖见 `tap/requirements.txt`，不能据此认为所有历史脚本都具有同一环境。

## 当前结果的限制

测试集已使用四轮；final_v4 为单种子。共享协方差更新仍存在未计入存储量的 fp64 scatter；一些报告字节超出名义预算。详见 [结果汇总](summary/RESULTS_OVERVIEW.md) 与 [TAP 历史对比](TAP_COMPARISON.md)。归档保留这些问题，不将现有数据包装成已经解决的问题。

## 来源

远程目录：`/user/xiaohuiyu/clip-based-cil`。参考框架：[LAMDA-CL/C3Box](https://github.com/LAMDA-CL/C3Box)，原始提交 `a5be68ceeac2a9fc3e3bcab3f1a506342126c66c`。上游许可保留在各自目录内；本次归档未替第三方代码或数据授予新许可。

文件级完整性和附件恢复方法见 [archive/README.md](archive/README.md)。
