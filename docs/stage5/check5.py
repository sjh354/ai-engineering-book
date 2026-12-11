import difflib
import glob
import os
import re
import sys

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "base")
END = ("## 핵심 정리", "## 이해도 확인", "## 실습 프로젝트", "## 참고 자료")
ID = re.compile(r"\{#(sec-[^}]+)\}")


def sections(lines):
    out, key, buf = [], "__intro__", []
    for ln in lines:
        if ln.startswith("## "):
            out.append((key, buf))
            key, buf = ln, []
        buf.append(ln)
    out.append((key, buf))
    return out


def num(h):
    m = re.match(r"## (\d+)\.", h)
    return m.group(1) if m else None


def latex_cmds(text):
    return set(re.findall(r"\\[A-Za-z]+", "".join(re.findall(r"\$\$?[^$]+\$\$?", text))))


def main():
    args = sys.argv[1:]
    allow = set()
    if args and args[0].startswith("--allow="):
        allow = {a for a in args.pop(0)[8:].split(",") if a}
    path = args[0]
    name = os.path.basename(path)
    base = open(os.path.join(BASE, name)).read()
    new = open(path).read()
    bad = 0

    bsec = sections(base.split("\n"))
    nsec = {k: v for k, v in sections(new.split("\n"))}
    nkeys = [k for k, _ in sections(new.split("\n"))]
    for key, blines in bsec:
        if key == "__intro__" or key.startswith(END) or num(key) in allow:
            continue
        bid = ID.search(key)
        match = None
        strip = lambda h: re.sub(r"^## \d+\.\s*", "", h)
        for k in nkeys:
            if k == key or (bid and bid.group(0) in k) or (not bid and strip(k) == strip(key)):
                match = k
                break
        if match is None:
            print(f"SECTION MISSING {key}")
            bad += 1
            continue
        if match != key:
            print(f"RENUMBERED {key} -> {match}")
        hn = lambda ls: [re.sub(r"^(#{3,}) \d+\.\d+(\.\d+)?", r"\1 N", l) for l in ls]
        if hn(nsec[match][1:]) != hn(blines[1:]):
            print(f"SECTION CHANGED {key}")
            for d in difflib.unified_diff(blines, nsec[match], lineterm="", n=0):
                if d.startswith(("+", "-")) and not d.startswith(("+++", "---")):
                    print("   ", d[:160])
            bad += 1

    bids = set(ID.findall(base))
    nids = ID.findall(new)
    if bids - set(nids):
        print("ID REMOVED", sorted(bids - set(nids)))
        bad += 1
    added = sorted(set(nids) - bids)
    if added:
        print("ID ADDED", added)
    allids = []
    for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(path)), "*.qmd")):
        allids += ID.findall(open(f).read())
    dup = sorted({i for i in allids if allids.count(i) > 1})
    if dup:
        print("ID DUPLICATE", dup)
        bad += 1

    for m in re.finditer(r"(?<!\[)@sec-[A-Za-z0-9-]+[가-힣]", new):
        print("BARE REF", m.group(0))
        bad += 1
    refs = set(re.findall(r"@(sec-[A-Za-z0-9-]+)", new))
    missing = sorted(r for r in refs if r not in set(allids))
    if missing:
        print("REF TO UNKNOWN ID", missing)
        bad += 1

    known = set()
    for f in glob.glob(os.path.join(BASE, "*.qmd")) + glob.glob(os.path.join(os.path.dirname(os.path.abspath(path)), "*.qmd")):
        if os.path.basename(f) != name:
            known |= latex_cmds(open(f).read())
    known |= latex_cmds(base)
    newcmds = sorted(latex_cmds(new) - known)
    if newcmds:
        print("NEW LATEX CMDS", newcmds)

    views = re.findall(r"^viewof (\w+)", new, flags=re.M)
    dv = sorted({v for v in views if views.count(v) > 1})
    if dv:
        print("OJS DUPLICATE", dv)
        bad += 1

    for bad_pat, label in [(r"이번 챕터|이 챕터|Chapter \d+~\d+", "OLD CHAPTER WORDING"), (r"—", "EM DASH"), (r"합니다\.|해요|에요", "POLITE ENDING")]:
        for i, ln in enumerate(new.split("\n"), 1):
            if re.search(bad_pat, ln) and not ln.startswith(("|", "    ")):
                if ln not in base.split("\n"):
                    print(f"{label} {i}: {ln[:120]}")
                    bad += 1

    print("violations", bad)


main()
