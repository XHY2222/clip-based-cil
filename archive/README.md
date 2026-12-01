# 归档范围与恢复

源目录：`/user/xiaohuiyu/clip-based-cil`；整理日期：2026-12-01（Asia/Shanghai）。服务器原始实验文件未修改。

| 内容 | 原始文件数 | 原始字节 | 保存位置 |
|---|---:|---:|---|
| 代码、结果、日志、配置、研究记录等 | 3,259 | 750,650,840 | Git 主分支，保持原路径 |
| 4 个预提取特征张量 | 4 | 371,329,045 | Release：`features.tar.gz` |
| C3Box 原嵌套 Git 元数据和 Python 字节码 | 54 | 39,662,677 | Release：`snapshot-metadata.tar.gz` |
| 图像／Parquet／CIFAR 原始数据集 | 30,038 | 4,644,468,424 | 按用户要求不上传 |
| 两个大型预训练模型权重 | 2 | 1,197,240,501 | 不上传，保留在服务器 |

模型权重为 `models/clip-vit-base-patch16/pytorch_model.bin`（598,641,023 字节）和 `models/laion400m_e32/open_clip_pytorch_model.bin`（598,599,478 字节）。特征 `.pt` 是实验中间数据，并非模型权重。

`source_inventory.jsonl` 对所有非数据集原始文件记录路径、字节数、SHA256 和保存去向。数据集仅记录上表的汇总数量和总字节，不上传图像或逐图清单。`snapshot.json` 记录归档范围；`release_assets.json` 和 `SHA256SUMS` 校验实际附件。

## 下载与校验

仓库为私有仓库，需要登录有权限的 GitHub 账号。使用已登录的 GitHub CLI：

```bash
gh release download snapshot-20261201 --repo XHY2222/clip-based-cil --dir /tmp/clip-cil-assets
(cd /tmp/clip-cil-assets && shasum -a 256 -c SHA256SUMS)
python3 scripts/verify_snapshot.py --assets-dir /tmp/clip-cil-assets
```

完整校验脚本需要 Python 3.11+，会验证 Git 中的 3,259 个原始文件、附件本身，以及附件内每个文件的哈希。不要直接解压 metadata 附件到代码工作树，以免 C3Box 再次成为嵌套 Git 仓库。

恢复特征到项目根目录：

```bash
tar -xzf /tmp/clip-cil-assets/features.tar.gz -C /path/to/clip-based-cil
```

如需查看原 C3Box Git 历史或字节码，请在独立目录解压：

```bash
mkdir -p /tmp/clip-cil-metadata
tar -xzf /tmp/clip-cil-assets/snapshot-metadata.tar.gz -C /tmp/clip-cil-metadata
```

整理脚本 `scripts/summarize_archive.py` 仅分析原始结果，不依赖这些特征，也不运行新的实验。完整实验复现仍需自行提供未上传的数据集与模型权重；历史代码中的绝对路径也需按运行环境调整。
