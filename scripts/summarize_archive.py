#!/usr/bin/env python3
"""Index existing experiment outputs; never train or overwrite original results."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "summary"


def load(rel):
    return json.loads((ROOT / rel).read_text())


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def final_v4():
    selected = load("results/final_v4/selection_frozen_before_test.json")
    rows = []
    for ds in ("cifar224", "imagenetr"):
        tap = load(f"results/tap/b0/{ds}.json")
        vals = {sr: load(f"results/final_v4/val_{ds}_sr{sr}.json") for sr in (32, 16)}
        tests = {sr: load(f"results/final_v4/test_{ds}_sr{sr}.json") for sr in (32, 16)}
        for b in ("1024", "1536", "2048", "4096", "8192", "16384", "32768", "full"):
            choice = selected[f"{ds}|{b}"]
            # Match the original validation-only selection, including its tie order.
            candidates = [(v["final"], sr, k) for sr, d in vals.items()
                          for k, v in d["summary"].items() if k.startswith(f"B{b}_")]
            best = max(candidates, key=lambda x: x[0])
            assert (best[1], best[2]) == (choice["shared_rank"], choice["key"])
            sr, k = choice["shared_rank"], choice["key"]
            d = tests[sr]
            v = d["summary"][k]
            assert abs(vals[sr]["summary"][k]["final"] - choice["val_final"]) < 1e-8
            rows.append(dict(dataset=ds, protocol="b0", split="test", nominal_budget_bytes=b,
                             reported_bytes_per_class=d["bytes"][b], shared_rank=sr, selected_key=k,
                             final_accuracy_pct=v["final"], average_accuracy_pct=v["avg"],
                             tap_final_accuracy_pct=tap["final_accuracy"], tap_average_accuracy_pct=tap["average_accuracy"],
                             delta_final_pp=v["final"] - tap["final_accuracy"],
                             delta_average_pp=v["avg"] - tap["average_accuracy"],
                             validation_final_pct=choice["val_final"],
                             source=f"results/final_v4/test_{ds}_sr{sr}.json",
                             selection_source="results/final_v4/selection_frozen_before_test.json",
                             torch_seed=d["config"]["torch_seed"], class_order_seed=d["config"]["class_order_seed"],
                             storage_caveat="Reported bytes omit the fp64 shared-covariance scatter accumulator."))
    dump("final_v4_selected.json", rows)
    return rows


def ablations():
    rows = []
    for module, budgets in (("low_bit_high_rank_minus_fp16", (1024, 2048, 4096, 8192)),
                            ("shared_residual_minus_isotropic", (1024, 2048))):
        for ds in ("cifar224", "imagenetr"):
            for b in budgets:
                cells = []
                for seed in (1993, 1994, 1995):
                    for vs in (0, 1):
                        if seed == 1993:
                            a = (f"results/route/{ds}/A_ufill_B{b}.json" if vs == 0 else
                                 f"results/route2/{ds}/s1_A_B{b}.json")
                            e = (f"results/route/{ds}/E3_pca16_B{b}.json" if vs == 0 else
                                 f"results/route2/{ds}/s1_E3_B{b}.json")
                            sh = f"results/route3/{ds}/shres_k16_s{vs}_B{b}.json"
                        else:
                            a = f"results/route3/{ds}/seed{seed}_A_s{vs}_B{b}.json"
                            e = f"results/route3/{ds}/seed{seed}_E3_s{vs}_B{b}.json"
                            sh = f"results/route3/{ds}/seed{seed}_shres16_s{vs}_B{b}.json"
                        positive, baseline = (a, e) if module.startswith("low_bit") else (sh, a)
                        p, n = load(positive), load(baseline)
                        assert p["args"]["val"] == n["args"]["val"] == 1
                        delta = 100 * (p["summary"]["beta1.0"]["final"] - n["summary"]["beta1.0"]["final"])
                        cells.append(dict(training_seed=seed, validation_split=vs, delta_final_pp=delta,
                                          positive_source=positive, baseline_source=baseline))
                rows.append(dict(module=module, dataset=ds, budget_bytes=b, split="validation",
                                 mean_delta_pp=sum(x["delta_final_pp"] for x in cells) / len(cells),
                                 positive_count=sum(x["delta_final_pp"] > 0 for x in cells), count=len(cells), cells=cells))
    dump("validation_ablations.json", rows)
    return rows


def catalog():
    rows, errors = [], []
    for p in sorted((ROOT / "results").rglob("*.json")):
        rel = p.relative_to(ROOT).as_posix()
        try:
            d = json.loads(p.read_text())
        except (ValueError, UnicodeError) as exc:
            errors.append(dict(source=rel, error=str(exc)))
            continue
        args, cfg = d.get("args", {}), d.get("config", {})
        summary = d.get("summary", {})
        kind = "experiment" if summary or "final_accuracy" in d else (
            "selection" if "selection" in p.name else "analysis_or_aggregate")
        phase = p.relative_to(ROOT / "results").parts[0] if len(p.relative_to(ROOT / "results").parts) > 1 else "root_analysis"
        split = ("validation" if args.get("val") == 1 else "test" if args.get("val") == 0 else
                 "validation" if phase == "tap_val" else "test" if phase == "tap" else "legacy_unspecified")
        # Legacy tensors store fractions; TAP-style 'stages' outputs store percentages.
        scale = 1 if "stages" in d else 100
        canonical = {}
        for key in ("beta1.0", "text"):
            if key not in summary:
                continue
            s = summary[key]
            canonical[key] = {name + "_pct": s[k] * scale for name, k in
                              (("final", "final"), ("average", "avg" if "avg" in s else "avg_inc"), ("forgetting", "forgetting")) if k in s}
        if "final_accuracy" in d:
            canonical["tap"] = dict(final_pct=d["final_accuracy"], average_pct=d["average_accuracy"])
        rows.append(dict(source=rel, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), role=kind, phase=phase,
                         dataset=args.get("dataset", d.get("dataset")), protocol=args.get("protocol", d.get("protocol")),
                         split=split, training_seed=args.get("seed", cfg.get("torch_seed")),
                         class_order_seed=cfg.get("class_order_seed"), validation_seed=args.get("val_seed"),
                         method=args.get("method", args.get("comp")), args=args,
                         summary_variant_count=len(summary), canonical_metrics=canonical,
                         bytes_per_class=d.get("bytes_per_class", d.get("bytes"))))
    (OUT / "run_catalog.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    stats = dict(json_files=len(rows) + len(errors), indexed=len(rows), parse_errors=errors,
                 by_phase=dict(Counter(x["phase"] for x in rows)), by_role=dict(Counter(x["role"] for x in rows)))
    dump("catalog_stats.json", stats)
    assert not errors, errors
    return stats


def report(rows, ab, stats):
    text = ["# 实验结果整理（2026-12-01）", "",
            "本汇总只读取既有 JSON，不重新训练或评估，不改写原始结果和选择文件。原始目录结构保持不变。", "",
            "## 当前主结果：final_v4，TAP b0，测试集第 4 轮", "",
            "选择按已保存的验证集选择文件读取，并重新验证其等于验证集候选中的最大值；未按测试集重新挑选。", "",
            "两个数据集统一使用：首任务 deep VPT（每层 5 tokens，3 epochs）后冻结；低位宽高秩 PCA 因子、6-bit 中心化均值、共享形状残差和文本融合。", "",
            "下表 final / avg 单位均为百分比，Δ 为相对同协议 TAP 复现的最终准确率百分点。预算列为名义值，B/类为原始 JSON 报告值。", "",
            "| 数据集 | 名义预算 | 报告 B/类 | final | avg | Δ TAP |", "|---|---:|---:|---:|---:|---:|"]
    for x in rows:
        ds = "CIFAR-100" if x["dataset"] == "cifar224" else "ImageNet-R"
        b = "full" if x["nominal_budget_bytes"] == "full" else f'{int(x["nominal_budget_bytes"]) / 1024:g} KiB'
        text.append(f'| {ds} | {b} | {x["reported_bytes_per_class"]:.2f} | {x["final_accuracy_pct"]:.2f} | {x["average_accuracy_pct"]:.2f} | {x["delta_final_pp"]:+.2f} |')
    text += ["", "原始来源：[冻结选择](../results/final_v4/selection_frozen_before_test.json)、[结果目录](../results/final_v4/)、[机器可读汇总](final_v4_selected.json)。", "",
             "## 结果边界与已知问题", "",
             "- 测试集累计使用 4 次，四轮结果均保留在 [TAP_COMPARISON.md](../TAP_COMPARISON.md)。本轮不是首次测试，也不能据此宣称完全独立的最终测试。", 
             "- final_v4 为单个训练种子；类别顺序 seed=1993，配置中的 torch_seed=1。此前 route 消融的训练 seed=1993/1994/1995，不能混用。",
             "- `ours_tap.py` 更新共享协方差时仍保留 512×512 fp64 scatter（2,097,152 字节），未计入报告字节。因此表中存储量不代表完整实际开销。",
             "- 多个小预算配置的报告字节已超过名义预算；上表按原始值展示，不将其称为严格预算内结果。",
             "- 早期 REPORT.md 使用不同骨干、数据划分及训练协议；route 系列是冻结 laion 特征上的验证集消融，不能与 final_v4 直接合并排名。",
             "- 单种子的微小差异不等于统计显著改进。", "",
             "## 已完成的多种子验证集消融", "",
             "以下每项均为 3 个训练种子 × 2 个验证划分，读取 beta1.0；只在各自相同协议内做差。", "",
             "| 组件比较 | 数据集 | 预算 KiB | 平均 Δ final（百分点） | 正收益次数 |", "|---|---|---:|---:|---:|"]
    for x in ab:
        name = "低位宽高秩 − fp16 PCA" if x["module"].startswith("low_bit") else "共享形状残差 − 各向同性残差"
        text.append(f'| {name} | {x["dataset"]} | {x["budget_bytes"] // 1024} | {x["mean_delta_pp"]:+.2f} | {x["positive_count"]}/{x["count"]} |')
    text += ["", "来源和全部六个差值见 [validation_ablations.json](validation_ablations.json)。跨类自适应分配和判别加权未显示稳定收益，机制证据见 [ROUTE_RESULTS.md](../ROUTE_RESULTS.md)。", "",
             "## 全量实验索引", "", f'共扫描 {stats["json_files"]} 个结果 JSON，解析错误 {len(stats["parse_errors"])} 个。选择、聚合和分析文件单独标记，不将每个 JSON 都计作一次独立实验。', "",
             "[run_catalog.jsonl](run_catalog.jsonl) 每个 JSON 一条记录，包含来源哈希、阶段、数据集、划分、参数、种子和原始 summary 的变体数量。`canonical_metrics` 只摘取固定 beta1.0／text／TAP 项，不按测试集选最优。缺少显式 val 标志的早期记录标为 legacy_unspecified。", "",
             "| 阶段目录 | JSON 数量 |", "|---|---:|"]
    text += [f"| {k} | {v} |" for k, v in sorted(stats["by_phase"].items())]
    text += ["", "## 阅读顺序", "", "1. 本汇总及 final_v4_selected.json：当前结果和限制。", "2. TAP_COMPARISON.md：四轮测试历史。", "3. ROUTE_RESULTS.md：路线修正、多种子验证与机制分析。", "4. REPORT.md：早期冻结／提示适配实验。", "5. METHOD_SUMMARY.md、路线修正.md 和 proposal/：方法设计和研究过程。", "6. results/、logs/ 和原始任务列表：完整实验输出和运行记录。", ""]
    (OUT / "RESULTS_OVERVIEW.md").write_text("\n".join(text))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    stats = catalog()
    rows = final_v4()
    ab = ablations()
    report(rows, ab, stats)
    print(json.dumps(dict(indexed_json=stats["indexed"], selected_results=len(rows), ablation_groups=len(ab)), ensure_ascii=False))
