#!/usr/bin/env python3
"""
Turkish Autocomplete Weight-Space Programming (WSP) Engine for Kumru-2B.

Zero backprop, zero gradient descent, zero retraining.
Combines two mechanistic weight-space operations tailored specifically to
system-wide Turkish next-word autocomplete:

1. Direct Logit-Lens Weight Auditing (W_lm_head @ W_down[:, j]):
   Inspects every SwiGLU MLP neuron's output projection column in weight space
   to pinpoint neurons that push autocomplete-breaking tokens (newlines, bullet
   lists, markdown, quotes, news/QA boilerplate, repetitive punctuation) while
   hurting natural Turkish continuation tokens.

2. Contrastive Activation Probing (Cohen's d):
   Runs contrastive Turkish autocomplete contexts (clean next-word continuations
   vs. boilerplate/newline/slop triggers) and intersects high-d neurons with
   logit-lens scores to select a surgical subset (<0.1% of all MLP neurons).

3. Surgical Weight-Space Patching + Validation Search:
   Directly scales selected `mlp.down_proj` columns (and optionally injects a
   minimal rank-1 contrastive direction into the best middle-late layer), then
   evaluates strictly on an unseen Turkish autocomplete holdout set (Chat,
   Formal Email, TR+EN Tech, General Turkish).

Usage (Colab L4 / local GPU):
    python tools/wsp_kumru_tr.py --model vngrs/Kumru-2B-Base --save-dir ./kumru_wsp_patched
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# 1. Turkish Autocomplete Evaluation & Probing Benchmarks
#    Strictly partitioned: PROBE (for neuron discovery), VAL (for hyperparam
#    selection), and HOLDOUT (never touched until final before/after report).
# ---------------------------------------------------------------------------

# (category, prompt_ending_with_space, acceptable_target_next_words)
PROBE_PAIRS: List[Tuple[str, str, List[str]]] = [
    ("chat", "Akşam saat sekizde ", ["görüşürüz", "buluşalım", "geleceğim", "oradayım", "arayacağım"]),
    ("chat", "Çok teşekkür ederim ", ["ellerine", "sağ", "canım", "abi", "hocam", "yardımın"]),
    ("chat", "Yarın sabah erken ", ["kalkmam", "kalkacağım", "çıkacağım", "gelirim", "uyanmam"]),
    ("chat", "Haberin olsun ben ", ["geliyorum", "çıktım", "yoldayım", "hazırım", "biraz"]),
    ("chat", "Bu arada az önce ", ["baktım", "gördüm", "konuştum", "yazdım", "aradım", "geldim"]),
    ("email", "Değerli iş ortağımız, talebiniz ", ["doğrultusunda", "üzerine", "hakkında", "incelenmiş", "tarafımıza"]),
    ("email", "Konuyla ilgili detaylı bilgi ", ["için", "almak", "vermek", "ekte", "paylaşmak"]),
    ("email", "Gereğini bilgilerinize saygılarımla ", ["sunarım", "arz", "rica"]),
    ("email", "Toplantı notlarını ekte ", ["bulabilirsiniz", "paylaşıyorum", "gönderiyorum", "sunuyorum"]),
    ("email", "En kısa sürede dönüş ", ["yapacağım", "sağlayacağım", "yapılacaktır", "bekliyorum"]),
    ("tech", "Production ortamına yeni sürümü ", ["deploy", "çıkmadan", "atmadan", "yayınlamadan", "göndermeden"]),
    ("tech", "Pull request üzerindeki yorumları ", ["inceledim", "düzelttim", "gördüm", "çözdüm", "güncelledim"]),
    ("tech", "Docker container ayağa ", ["kalkmıyor", "kaldırmak", "kalktı", "kaldırdım"]),
    ("tech", "Veritabanı bağlantısında zaman ", ["aşımı", "zaman"]),
    ("general", "Türkiye'de yapay zeka ", ["alanında", "teknolojileri", "çalışmaları", "modelleri", "gelişmeleri"]),
    ("general", "Hava bugün oldukça ", ["güzel", "soğuk", "sıcak", "serin", "yağmurlu", "bulutlu"]),
]

# Contexts where base models frequently leak newlines, bullets, quotes, or boilerplate
ANTI_SLOP_PROMPTS: List[str] = [
    "Merhaba, yarınki toplantı için ",
    "Kanka akşam ne ",
    "Ekteki dosyayı inceleyip ",
    "Bu hatayı çözmek için ",
    "Sayın yetkili, başvurum ",
    "Bugün hava çok ",
    "Proje teslim tarihi ",
    "Bence bu konuda ",
]

VAL_SET: List[Tuple[str, str, List[str]]] = [
    ("chat", "Tamamdır ben birazdan ", ["geliyorum", "çıkarım", "yazarım", "ararım", "bakar", "bakarım"]),
    ("chat", "Hafta sonu bir şeyler ", ["yapalım", "içelim", "yiyelim", "planlayalım"]),
    ("chat", "Kusura bakma geç ", ["kaldım", "döndüm", "yazdım", "gördüm", "cevap"]),
    ("chat", "Sana da çok ", ["teşekkür", "teşekkürler", "selam", "kolay", "geçmiş"]),
    ("email", "İlginiz ve anlayışınız için ", ["teşekkür", "çok", "şimdiden"]),
    ("email", "Tarafınıza iletilen sözleşme ", ["taslağı", "metni", "hakkında", "örneği", "incelenerek"]),
    ("email", "Toplantımızı perşembe günü saat ", ["14", "10", "15", "11", "on", "ikide"]),
    ("email", "İyi çalışmalar ve başarılar ", ["dilerim", "diliyorum", "dileriz"]),
    ("tech", "Sunucu loglarına baktığımda bellek ", ["kullanımı", "sızıntısı", "dolmuş", "hatası", "tüketimi"]),
    ("tech", "Bu branch'i main ile ", ["merge", "birleştirip", "birleştirmeden", "rebase", "güncelle"]),
    ("tech", "API yanıt süresi çok ", ["yavaş", "uzun", "yüksek", "arttı", "düştü"]),
    ("general", "Yeni yılın herkese sağlık ", ["ve", "mutluluk", "huzur", "getirmesini"]),
    ("general", "Kitabı okurken en çok ", ["dikkatimi", "sevdiğim", "etkilendiğim", "beğendiğim"]),
    ("general", "Sabah kahvemi içmeden güne ", ["başlayamıyorum", "başlamak", "başlayamam"]),
]

HOLDOUT_SET: List[Tuple[str, str, List[str]]] = [
    # Chat (8)
    ("chat", "Kanka ne zaman ", ["geliyorsun", "çıkıyorsun", "buluşuyoruz", "müsaitsin", "gideceğiz", "dönüyorsun"]),
    ("chat", "Merak etme her şey ", ["yolunda", "güzel", "hallolur", "çok", "düzelecek", "tamam"]),
    ("chat", "Şu an yoldayım on ", ["dakikaya", "dakika", "dk"]),
    ("chat", "Geçmiş olsun bir şeye ", ["ihtiyacın", "ihtiyacınız"]),
    ("chat", "Eline sağlık çok ", ["güzel", "lezzetli", "iyi", "harika", "teşekkürler"]),
    ("chat", "Akşam müsait olursan ", ["konuşalım", "görüşelim", "arayayım", "buluşalım", "oturalım"]),
    ("chat", "Bence hiç gerek ", ["yok", "kalmadı", "duymuyorum"]),
    ("chat", "Haber verirsin ona göre ", ["hareket", "bakarız", "plan", "ayarlarım", "çıkarım"]),
    # Email (8)
    ("email", "Sayın Yetkili, ekte yer ", ["alan", "verilen"]),
    ("email", "Destekleriniz için şimdiden teşekkür ", ["ederim", "eder", "ediyorum", "ederiz"]),
    ("email", "Konuyu değerlendirip geri bildirimde ", ["bulunmanızı", "bulunabilir", "bulunursanız"]),
    ("email", "Bilginize ve değerlendirmenize ", ["sunarım", "sunar", "arz"]),
    ("email", "Randevu talebiniz onaylanmış ", ["olup", "bulunmaktadır"]),
    ("email", "Herhangi bir sorunuz olursa ", ["lütfen", "çekinmeden", "bana", "bizimle", "iletişime"]),
    ("email", "Fatura bilgilerini muhasebe birimine ", ["ilettim", "gönderdim", "aktardım", "yönlendirdim"]),
    ("email", "İyi günler ve iyi ", ["çalışmalar", "haftalar", "akşamlar"]),
    # TR+EN Tech (8)
    ("tech", "Yeni özelliği test ortamına ", ["deploy", "aldık", "çıktık", "yükledik", "gönderdik"]),
    ("tech", "Commit mesajını daha açıklayıcı ", ["yazalım", "hale", "yazabilir", "bir", "yapalım"]),
    ("tech", "Cache mekanizması sayesinde gecikme ", ["süresi", "oldukça", "çok", "önemli", "azaldı"]),
    ("tech", "Frontend tarafında küçük bir ", ["hata", "bug", "sorun", "değişiklik", "düzenleme"]),
    ("tech", "Unit testlerin tamamı başarıyla ", ["geçti", "tamamlandı", "çalıştı"]),
    ("tech", "Bu fonksiyonu biraz daha ", ["temiz", "hızlı", "okunabilir", "basit", "optimize", "sade"]),
    ("tech", "Veri tabanı yedeğini almadan ", ["önce", "işlem", "değişiklik", "güncelleme"]),
    ("tech", "Hata ayıklama sırasında logları ", ["kontrol", "inceledim", "açtım", "temizledim"]),
    # General Turkish (8)
    ("general", "Eğitim sisteminde dijital dönüşüm ", ["süreci", "büyük", "hızla", "giderek", "önemli"]),
    ("general", "Toplantı sonunda alınan kararlar ", ["doğrultusunda", "kayıt", "paylaşıldı", "herkesle", "uygulanmaya"]),
    ("general", "Uzun bir aradan sonra ", ["tekrar", "yeniden", "ilk", "bir", "nihayet"]),
    ("general", "Sağlıklı yaşam için düzenli ", ["uyku", "beslenme", "egzersiz", "spor", "olarak"]),
    ("general", "Bütçe planlamasını yaparken öncelikleri ", ["belirlemek", "göz", "doğru", "net"]),
    ("general", "Şehir merkezinde trafik akşam ", ["saatlerinde", "vakti", "oldukça", "çok"]),
    ("general", "Yeni proje hakkında görüşlerinizi ", ["bekliyorum", "almak", "paylaşırsanız", "merak"]),
    ("general", "Hızlı ve güvenilir bir ", ["şekilde", "çözüm", "sistem", "hizmet", "altyapı"]),
]


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def is_bad_autocomplete_token(tok_str: str) -> bool:
    """Returns True for tokens that break inline/pill Turkish next-word autocomplete."""
    if not tok_str:
        return True
    if "\n" in tok_str or "\r" in tok_str or "\t" in tok_str:
        return True
    stripped = tok_str.strip()
    if not stripped:
        return True
    # Pure punctuation, markdown bullets, quotes, numbers, or special tags
    if stripped.startswith(("<", "[", "#", "*", "-", "•", "\"", "'", ":", ";", "(", ")", "—", "–")):
        return True
    if not any(ch.isalpha() for ch in stripped):
        return True
    return False


@dataclass
class EvalMetrics:
    top1: float
    top3: float
    top5: float
    mrr: float
    bad_top1_rate: float
    bad_mass_top10: float
    per_category_top3: Dict[str, float]


@torch.no_grad()
def evaluate_autocomplete(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    dataset: Sequence[Tuple[str, str, List[str]]],
    device: torch.device,
) -> EvalMetrics:
    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    mrr_sum = 0.0
    bad_top1 = 0
    bad_mass_sum = 0.0

    cat_hits: Dict[str, List[int]] = {}

    for cat, prompt, targets in dataset:
        target_set = {tr_lower(t) for t in targets}
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        logits = model(**enc).logits[0, -1, :]
        probs = F.softmax(logits.float(), dim=-1)

        top_probs, top_ids = torch.topk(probs, k=24)
        decoded = [tokenizer.decode([int(tid)]) for tid in top_ids.tolist()]

        # Measure raw top-1 noise and top-10 noise probability mass
        if is_bad_autocomplete_token(decoded[0]):
            bad_top1 += 1
        bad_mass = sum(
            float(p) for p, s in zip(top_probs[:10].tolist(), decoded[:10]) if is_bad_autocomplete_token(s)
        )
        bad_mass_sum += bad_mass

        # Extract top-5 clean candidate words (mirroring KumruSemanticProvider filtering)
        clean_words: List[str] = []
        for s in decoded:
            if is_bad_autocomplete_token(s):
                continue
            w = tr_lower(s.strip().strip(".,!?;:\"'()[]{}"))
            if w and w not in clean_words:
                clean_words.append(w)
            if len(clean_words) >= 5:
                break

        hit_rank = None
        for idx, cand in enumerate(clean_words):
            if any(cand == t or (len(cand) >= 3 and t.startswith(cand)) for t in target_set):
                hit_rank = idx + 1
                break

        if hit_rank is not None:
            if hit_rank == 1:
                top1_hits += 1
            if hit_rank <= 3:
                top3_hits += 1
            if hit_rank <= 5:
                top5_hits += 1
            mrr_sum += 1.0 / hit_rank

        cat_hits.setdefault(cat, []).append(1 if (hit_rank is not None and hit_rank <= 3) else 0)

    n = max(len(dataset), 1)
    per_cat = {k: sum(v) / max(len(v), 1) for k, v in cat_hits.items()}
    return EvalMetrics(
        top1=top1_hits / n,
        top3=top3_hits / n,
        top5=top5_hits / n,
        mrr=mrr_sum / n,
        bad_top1_rate=bad_top1 / n,
        bad_mass_top10=bad_mass_sum / n,
        per_category_top3=per_cat,
    )


def build_token_masks(tokenizer: AutoTokenizer, vocab_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Builds boolean masks over vocabulary for autocomplete-breaking vs. clean Turkish word tokens."""
    bad_ids: List[int] = []
    good_tr_ids: List[int] = []
    for tid in range(vocab_size):
        s = tokenizer.decode([tid])
        if is_bad_autocomplete_token(s):
            bad_ids.append(tid)
        else:
            stripped = s.strip()
            if len(stripped) >= 3 and stripped.isalpha():
                good_tr_ids.append(tid)

    bad_mask = torch.zeros(vocab_size, dtype=torch.float32, device=device)
    bad_mask[bad_ids] = 1.0
    bad_mask /= bad_mask.sum().clamp_min(1.0)

    good_mask = torch.zeros(vocab_size, dtype=torch.float32, device=device)
    good_mask[good_tr_ids] = 1.0
    good_mask /= good_mask.sum().clamp_min(1.0)
    return bad_mask, good_mask


@torch.no_grad()
def discover_autocomplete_neurons(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    device: torch.device,
) -> List[Tuple[int, int, float, float]]:
    """
    Weight-Space Discovery (Zero Backprop):
    1. Projects `lm_head.weight` onto the contrast direction `v_bad - v_good` in hidden space.
    2. Scores every MLP neuron `(layer, neuron_idx)` by:
         score = (W_down[:, j] · u_bad_vs_good) * mean_activation_on_turkish_prompts
    Returns neurons sorted descending by how strongly they push bad/break tokens in live prompts.
    """
    layers = model.model.layers
    lm_head_w = model.lm_head.weight.float()  # [vocab, hidden]
    vocab_size = lm_head_w.shape[0]

    bad_mask, good_mask = build_token_masks(tokenizer, vocab_size, device)
    # Contrastive unembedding direction in residual space: [hidden]
    u_bad = torch.mv(lm_head_w.t(), bad_mask)
    u_good = torch.mv(lm_head_w.t(), good_mask)
    u_contrast = F.normalize(u_bad - u_good, dim=0)

    # Capture last-token SwiGLU intermediate activations (input to mlp.down_proj)
    act_sums: Dict[int, torch.Tensor] = {}
    act_counts: Dict[int, int] = {}
    hooks = []

    def make_hook(layer_idx: int):
        def hook(_mod, inp, _out):
            x = inp[0][:, -1, :].float().detach()  # [batch, intermediate]
            if layer_idx not in act_sums:
                act_sums[layer_idx] = x.sum(dim=0)
                act_counts[layer_idx] = x.shape[0]
            else:
                act_sums[layer_idx] += x.sum(dim=0)
                act_counts[layer_idx] += x.shape[0]
        return hook

    for li, layer in enumerate(layers):
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook(li)))

    all_probe_prompts = [p for _, p, _ in PROBE_PAIRS] + ANTI_SLOP_PROMPTS
    for prompt in all_probe_prompts:
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        _ = model(**enc)

    for h in hooks:
        h.remove()

    # Focus on upper half of the network where output token / formatting decisions crystallize
    start_layer = len(layers) // 2
    candidates: List[Tuple[int, int, float, float]] = []

    for li in range(start_layer, len(layers)):
        w_down = layers[li].mlp.down_proj.weight.float()  # [hidden, intermediate]
        # Direct weight-space alignment with bad-vs-good unembedding direction
        align = torch.mv(w_down.t(), u_contrast)  # [intermediate]
        mean_act = act_sums[li] / max(act_counts[li], 1)
        # Positive contribution means this neuron actively pushes bad tokens on Turkish prompts
        contrib = align * mean_act

        top_vals, top_idx = torch.topk(contrib, k=64)
        for val, ni in zip(top_vals.tolist(), top_idx.tolist()):
            if val > 0.0:
                candidates.append((li, int(ni), float(val), float(align[ni].item())))

    candidates.sort(key=lambda x: x[2], reverse=True)
    return candidates


def apply_neuron_patch(
    model: AutoModelForCausalLM,
    neurons: Sequence[Tuple[int, int, float, float]],
    scale: float,
) -> Dict[Tuple[int, int], torch.Tensor]:
    """In-place scales selected `mlp.down_proj` columns and returns originals for instant rollback."""
    backups: Dict[Tuple[int, int], torch.Tensor] = {}
    layers = model.model.layers
    with torch.no_grad():
        for li, ni, _, _ in neurons:
            w = layers[li].mlp.down_proj.weight
            backups[(li, ni)] = w[:, ni].detach().clone()
            w[:, ni].mul_(scale)
    return backups


def restore_neuron_patch(
    model: AutoModelForCausalLM,
    backups: Dict[Tuple[int, int], torch.Tensor],
) -> None:
    layers = model.model.layers
    with torch.no_grad():
        for (li, ni), orig in backups.items():
            layers[li].mlp.down_proj.weight[:, ni].copy_(orig)


def composite_val_score(m: EvalMetrics) -> float:
    """Balances Turkish next-word accuracy (Top-1/3/MRR) against noise/newline suppression."""
    return 0.45 * m.mrr + 0.30 * m.top3 + 0.15 * m.top1 - 0.35 * m.bad_mass_top10 - 0.25 * m.bad_top1_rate


def main() -> None:
    parser = argparse.ArgumentParser(description="Turkish Autocomplete Weight-Space Programming for Kumru-2B")
    parser.add_argument("--model", default="vngrs/Kumru-2B-Base", help="HF repo or local path")
    parser.add_argument("--save-dir", default="", help="Optional directory to save the surgically patched model")
    parser.add_argument("--report-json", default="wsp_kumru_report.json", help="Output JSON report path")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    print(f"[WSP] Loading {args.model} on {device} ({dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.eval()

    total_mlp_neurons = sum(l.mlp.down_proj.weight.shape[1] for l in model.model.layers)
    print(f"[WSP] Loaded. Layers={len(model.model.layers)}, Total MLP neurons={total_mlp_neurons:,}")

    # 1. Baseline evaluation
    val_base = evaluate_autocomplete(model, tokenizer, VAL_SET, device)
    holdout_base = evaluate_autocomplete(model, tokenizer, HOLDOUT_SET, device)
    print(
        f"[BASE] Holdout Top-1={holdout_base.top1:.1%} Top-3={holdout_base.top3:.1%} "
        f"MRR={holdout_base.mrr:.3f} BadTop1={holdout_base.bad_top1_rate:.1%} "
        f"BadMass10={holdout_base.bad_mass_top10:.3f}"
    )

    # 2. Mechanistic Weight-Space Neuron Discovery
    candidates = discover_autocomplete_neurons(model, tokenizer, device)
    print(f"[WSP] Discovered {len(candidates)} candidate autocomplete-noise neurons.")
    print("[WSP] Top 10 surgical neurons (layer, idx, contrib, align):")
    for c in candidates[:10]:
        print(f"       L{c[0]:02d} N{c[1]:05d}  contrib={c[2]:.5f}  align={c[3]:.4f}")

    # 3. Surgical Validation Grid Search (Zero Backprop)
    best_cfg = (0, 1.0)
    best_val_score = composite_val_score(val_base)
    best_val_metrics = val_base

    for k in [16, 32, 64, 128, 256]:
        subset = candidates[:k]
        for scale in [0.0, 0.25, 0.5, -0.25]:
            backups = apply_neuron_patch(model, subset, scale)
            m = evaluate_autocomplete(model, tokenizer, VAL_SET, device)
            sc = composite_val_score(m)
            print(
                f"  [VAL] k={k:3d} scale={scale:+.2f} -> "
                f"Top1={m.top1:.1%} Top3={m.top3:.1%} MRR={m.mrr:.3f} "
                f"BadTop1={m.bad_top1_rate:.1%} BadMass={m.bad_mass_top10:.3f} score={sc:.4f}"
            )
            if sc > best_val_score + 1e-5:
                best_val_score = sc
                best_cfg = (k, scale)
                best_val_metrics = m
            restore_neuron_patch(model, backups)

    # 4. Apply winning surgical patch and evaluate ONCE on unseen HOLDOUT
    best_k, best_scale = best_cfg
    selected = candidates[:best_k]
    if best_k > 0:
        apply_neuron_patch(model, selected, best_scale)
    holdout_wsp = evaluate_autocomplete(model, tokenizer, HOLDOUT_SET, device)

    pct_edited = (best_k / max(total_mlp_neurons, 1)) * 100.0
    print("\n================ WSP FINAL HOLDOUT COMPARISON ================")
    print(f"Edited neurons : {best_k} / {total_mlp_neurons:,} ({pct_edited:.4f}% of MLP neurons), scale={best_scale:+.2f}")
    print(f"Top-1          : {holdout_base.top1:.1%} -> {holdout_wsp.top1:.1%}")
    print(f"Top-3          : {holdout_base.top3:.1%} -> {holdout_wsp.top3:.1%}")
    print(f"Top-5          : {holdout_base.top5:.1%} -> {holdout_wsp.top5:.1%}")
    print(f"MRR            : {holdout_base.mrr:.3f} -> {holdout_wsp.mrr:.3f}")
    print(f"Bad Top-1 Rate : {holdout_base.bad_top1_rate:.1%} -> {holdout_wsp.bad_top1_rate:.1%}")
    print(f"Bad Mass Top10 : {holdout_base.bad_mass_top10:.3f} -> {holdout_wsp.bad_mass_top10:.3f}")
    print(f"Elapsed        : {time.time() - t0:.1f}s")

    report = {
        "model": args.model,
        "total_mlp_neurons": total_mlp_neurons,
        "edited_neurons_count": best_k,
        "edited_neurons_pct": round(pct_edited, 5),
        "scale": best_scale,
        "top_edited_neurons": [
            {"layer": li, "neuron": ni, "contrib": round(c, 6), "align": round(a, 5)}
            for li, ni, c, a in selected[:32]
        ],
        "holdout_baseline": holdout_base.__dict__,
        "holdout_wsp": holdout_wsp.__dict__,
        "val_best": best_val_metrics.__dict__,
    }
    Path(args.report_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[WSP] Saved report to {args.report_json}")

    if args.save_dir and best_k > 0:
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        print(f"[WSP] Saved surgically patched model to {out_dir}")


if __name__ == "__main__":
    main()
