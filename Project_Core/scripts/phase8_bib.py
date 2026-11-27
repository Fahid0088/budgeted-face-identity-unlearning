"""Build the paper bibliography from verified sources (Phase 8).

    python Project_Core/scripts/phase8_bib.py --out Technical_Research_Paper/paper/references.bib

DOI entries: BibTeX is fetched from doi.org content negotiation (the registration agency's record), the key is
replaced with a stable one, and the DOI must resolve. Entries without a DOI (arXiv, CVF Open Access, OpenReview,
PMLR) carry metadata checked on the arXiv API or the venue page on 2026-11-20 and a working URL that is
requested here. Writes <out> and <out>.verification.csv; refuses to overwrite either.
"""

import argparse
import csv
import re
import time
import urllib.request
from pathlib import Path

UA = {"User-Agent": "research-literature-check/1.0"}
DOI = {  # key: (doi, role in the paper)
    "rizwan2026impair": ("10.1007/s12559-026-10597-4", "journal base-paper candidate; impair-repair with a retained subset"),
    "yu2026vec2null": ("10.1109/tifs.2026.3734767", "journal candidate; one-shot face unlearning (metadata only, text not read)"),
    "wang2026nhle": ("10.1038/s41598-026-40379-9", "journal candidate; class unlearning with few forget samples"),
    "zakharov2026face": ("10.1109/wacvw68408.2026.00139", "forgetting method reproduced (HardDisp)"),
    "bonato2024retain": ("10.1007/978-3-031-73232-4_1", "precedent: repair with out-of-distribution images"),
    "chang2025retain": ("10.18653/v1/2025.findings-acl.310", "retain-set choice matters (LLM)"),
    "ruago2025": ("10.52202/085713-4855", "precedent: retain-free unlearning with OOD generator"),
    "sourcefree2025": ("10.1109/cvpr52734.2025.00466", "precedent: source-free unlearning"),
    "zeroshot2025proxy": ("10.24963/ijcai.2025/39", "precedent: proxy data for unlearning"),
    "kim2026forgetting": ("10.1016/j.engappai.2026.113785", "evaluation protocols of unlearning"),
    "shafi2026secure": ("10.1016/j.neucom.2025.131971", "attacks against unlearning"),
    "survey2025threats": ("10.1109/ojcs.2025.3543483", "survey: threats and attacks in unlearning"),
    "rover2026": ("10.1609/aaai.v40i7.37426", "identity unlearning against relearning attacks"),
    "feature2025distancing": ("10.1609/aaai.v39i3.32256", "feature-level unlearning trade-off"),
    "schroff2015facenet": ("10.1109/CVPR.2015.7298682", "foundational: FaceNet"),
    "wang2018cosface": ("10.1109/CVPR.2018.00552", "foundational: CosFace"),
    "liu2015celeba": ("10.1109/ICCV.2015.425", "foundational: CelebA"),
    "cao2018vggface2": ("10.1109/FG.2018.00020", "foundational: VGGFace2 pretraining"),
    "efron1979bootstrap": ("10.1214/aos/1176344552", "foundational: bootstrap"),
    "cao2015forget": ("10.1109/SP.2015.35", "foundational: machine unlearning"),
    "bourtoule2021sisa": ("10.1109/SP40001.2021.00019", "foundational: SISA unlearning"),
}
MANUAL = {  # verified on the arXiv API or the venue page; no DOI registered for the published version
    "lu2026adaptive": ("inproceedings", {
        "title": "Machine Unlearning via Adaptive Gradient Reweighting and Multi-stage Objective Optimization",
        "author": "Lu, Juxin and Shi, Haoyu and Wang, Mengyao and Zhang, Huaiwen",
        "booktitle": "Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)", "year": "2026",
        "url": "https://openaccess.thecvf.com/content/CVPR2026/html/Lu_Machine_Unlearning_via_Adaptive_Gradient_Reweighting_and_Multi-stage_Objective_Optimization_CVPR_2026_paper.html"},
        "class-weighting comparator (Lu-inspired adaptation); CVF page"),
    "chen2026tiureid": ("inproceedings", {
        "title": "{TIU-ReID}: Target Identity Unlearning for Person Re-Identification",
        "author": "Chen, Jingong and Kim, Dongyoun and Pack, Chulwoo and Huang, Jun and Won, Kwanghee",
        "booktitle": "Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition Workshops (CVPRW)", "year": "2026",
        "pages": "8506--", "url": "https://openaccess.thecvf.com/content/CVPR2026W/MUV/html/Chen_TIU-ReID_Target_Identity_Unlearning_for_Person_Re-Identification_CVPRW_2026_paper.html"},
        "identity unlearning for re-identification; CVF page"),
    "gao2026illusion": ("inproceedings", {
        "title": "An Illusion of Unlearning? Assessing Machine Unlearning Through Internal Representations",
        "author": "Gao, Yichen and Unal, Altay and Rangamani, Akshay and Zhu, Zhihui",
        "booktitle": "Proc. Int. Conf. Artificial Intelligence and Statistics (AISTATS), PMLR vol. 300", "year": "2026",
        "url": "https://arxiv.org/abs/2604.08271"}, "linear-probe and recovery attacks; arXiv API and PDF header"),
    "aghasanli2026poco": ("article", {
        "title": "Pull-to-Outlier \\& Contrastive Objective-level ({POCO}) Unlearning: A Framework for Sample and Objective Forgetting",
        "author": "Aghasanli, Agil and Angelov, Plamen", "journal": "Transactions on Machine Learning Research",
        "year": "2026", "url": "https://openreview.net/forum?id=KQxEwiA0VE"}, "representation-level forgetting; OpenReview"),
    "demin2025group": ("article", {
        "title": "Group-robust Machine Unlearning",
        "author": "De Min, Thomas and Roy, Subhankar and Lathuili{\\`e}re, St{\\'e}phane and Ricci, Elisa and Mancini, Massimiliano",
        "journal": "Transactions on Machine Learning Research", "year": "2025",
        "url": "https://openreview.net/forum?id=StSq7mpUVw"}, "group-level utility after unlearning; OpenReview"),
    "ha2025blind": ("misc", {
        "title": "Unlearning's Blind Spots: Over-Unlearning and Prototypical Relearning Attack",
        "author": "Ha, SeungBum and Park, Saerom and Yoon, Sung Whan", "year": "2025",
        "howpublished": "arXiv:2506.01318", "url": "https://arxiv.org/abs/2506.01318"},
        "prototype relearning attack; arXiv API (preprint)"),
    "shamsian2025orthograd": ("misc", {
        "title": "Go Beyond Your Means: Unlearning with Per-Sample Gradient Orthogonalization",
        "author": "Shamsian, Aviv and Shaar, Eitan and Navon, Aviv and Chechik, Gal", "year": "2025",
        "howpublished": "arXiv:2503.02312", "url": "https://arxiv.org/abs/2503.02312"},
        "closest precedent: small and proxy retain sets; arXiv full text read"),
    "lee2025similarities": ("inproceedings", {
        "title": "On the Similarities of Embeddings in Contrastive Learning",
        "author": "Lee, Chungpa and Lim, Sehee and Lee, Kibok and Sohn, Jy-yong",
        "booktitle": "Proc. Int. Conf. Machine Learning (ICML)", "year": "2025",
        "url": "https://arxiv.org/abs/2506.09781"}, "similarity bound in contrastive learning; arXiv API"),
    "dolgova2026neighbors": ("misc", {
        "title": "Forgetting Has Neighbors: Localized Collateral Forgetting in Machine Unlearning",
        "author": "Dolgova, Polina and Stich, Sebastian U.", "year": "2026", "howpublished": "arXiv:2605.31317",
        "url": "https://arxiv.org/abs/2605.31317"}, "local collateral damage; arXiv API (preprint)"),
    "le2026decaf": ("misc", {
        "title": "{DECAF}: De-Clustering for Adaptive Representational Unlearning",
        "author": "Le, Anjie and Peng, Can and Guo, Hongcheng and Noble, J. Alison", "year": "2026",
        "howpublished": "ICML 2026 CATS Workshop, arXiv:2607.23934", "url": "https://arxiv.org/abs/2607.23934"},
        "clustering attack on forgotten features; arXiv API"),
    "bushipaka2026grace": ("misc", {
        "title": "{GRACE}: Gradient-guided Coreset Selection for {LLM} Unlearning",
        "author": "Bushipaka, Praveen and D'Angelo, Andrea and Passaro, Lucia and Cucinotta, Tommaso", "year": "2026",
        "howpublished": "arXiv:2608.28361", "url": "https://arxiv.org/abs/2608.28361"},
        "retain coreset selection; arXiv API (preprint)"),
}


def fetch(url, accept=None):
    headers = dict(UA)
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, r.read().decode("utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    log = out.with_suffix(".bib.verification.csv")
    if out.exists() or log.exists():
        raise SystemExit("bibliography exists; refusing to overwrite")
    entries, rows = [], []
    for key, (doi, role) in DOI.items():
        try:
            status, bib = fetch(f"https://doi.org/{doi}", "application/x-bibtex")
            bib = re.sub(r"^@(\w+)\{[^,]*,", lambda m: f"@{m.group(1)}{{{key},", bib.strip(), count=1)
            entries.append(bib)
            title = re.search(r"title\s*=\s*\{(.+?)\},", bib)
            rows.append({"key": key, "doi": doi, "status": "doi resolves; publisher BibTeX", "http": status,
                         "title": title.group(1) if title else "", "role": role})
        except Exception as e:  # noqa: BLE001 - every failure is logged, nothing is invented
            rows.append({"key": key, "doi": doi, "status": f"FAILED: {e}", "http": "", "title": "", "role": role})
        time.sleep(0.5)
    for key, (kind, fields, role) in MANUAL.items():
        try:
            status, _ = fetch(fields["url"])
        except Exception as e:  # noqa: BLE001
            status = f"FAILED: {e}"
        body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items())
        entries.append(f"@{kind}{{{key},\n{body}\n}}")
        rows.append({"key": key, "doi": "", "status": "no DOI; metadata checked on venue page or arXiv API",
                     "http": status, "title": fields["title"], "role": role})
        time.sleep(0.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as s:
        s.write("% Generated by Project_Core/scripts/phase8_bib.py on 2026-11-20; check every entry before submission.\n\n")
        s.write("\n\n".join(entries) + "\n")
    with log.open("x", newline="", encoding="utf-8") as s:
        w = csv.DictWriter(s, fieldnames=["key", "doi", "status", "http", "title", "role"])
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if str(r["status"]).startswith("FAILED") or str(r["http"]).startswith("FAILED")]
    print(f"{len(rows)} entries, {len(bad)} failures")
    for r in bad:
        print("FAILED", r["key"], r["status"], r["http"])


if __name__ == "__main__":
    main()
