"""Combine verified large runs and the original comparison, retaining all trials."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import math
import re
import shutil
from statistics import median

from report import OUT, HERE, HEADER, LABELS, OPS, write
from plot import PRIMARY, OTHER


def expect(kind):
    gpu = ("halo_gpu", "icicle")
    if kind == "ntt":
        return {(b,op) for b in gpu for op in ("mul","bare_quotient","ntt","ntt_host")}
    if kind.startswith("msm"):
        names = {"msm": (*gpu, "blitzar"), "msm_halo": gpu[:1],
                 "msm_icicle": gpu[1:], "msm_blitzar": ("blitzar",)}[kind]
        return {(b,"msm_host") for b in names} | {(b,"msm") for b in names if b!="blitzar"}
    if kind == "coset":
        return {("flash","coset_ntt"),("flash","coset_ntt_host")}
    if kind == "cuzk_ops":
        return {("cuzk",op) for op in ("ntt","bare_quotient","msm")}
    if kind == "mega_ops":
        return {("mega",op) for op in ("ntt","bare_quotient","mul","ntt_host")}
    b = {"cuzk_split":"cuzk","mega_sync":"mega","halo_compact":"halo_gpu_public","mega_zero":"mega","mega_large":"mega","tensor_compact":"tensor","flash_compact":"flash"}.get(kind,kind)
    return {(b,"proof"),(b,"quotient")} if b.startswith("halo") or b=="mega" else {(b,"proof")}


def validate(kind, k, count, rows, log):
    expected = {(b,op,r) for b,op in expect(kind) for r in range(1, count+1)}
    if kind=="cuzk_split":
        # Proof-only campaigns skip the separate 2^14 calibration. Require
        # split mode plus every per-proof independent pairing check below.
        assert "cuZK private MSM split into 2N + N points" in log
    if kind=="halo_compact":
        assert "matched two independently verified" in log
    if kind=="flash_compact":
        assert "verified identical standard and compact proofs" in log
    if kind=="tensor_compact":
        assert "verified identical resident and compact proofs" in log
    values = {}
    for b,op,size,domain,rep,ms in rows:
        assert b in LABELS and op in OPS and size==k and ms>0 and math.isfinite(ms)
        d = k
        if op in ("proof","quotient"):
            if b.startswith("halo"):
                d += 1
            elif b == "mega":
                d = max(10, k-4)
        assert domain==d, (b,k,domain,d)
        expected.remove((b,op,rep))
        values[b,op,rep] = ms
    if expected:
        raise ValueError(f"Missing records for {kind} {k} {expected}")
    if kind in ("tensor","tensor_compact","sql","sql_first"):
        windows=re.findall(r"^window,(\w+),(\d+),(\d+),(\d+),(\d+)$",log,re.MULTILINE)
        assert len(windows)==count+1
        previous_end = 0
        for i,(name,size,rep,t0,t1) in enumerate(windows):
            assert k==int(size) and i==int(rep) and int(t1)>int(t0)
            assert int(t0) >= previous_end, "Overlapping UTC proof windows"
            previous_end = int(t1)
            if i:
                # The UTC calls enclose Instant::now()/elapsed(). Extra time can
                # accrue outside the monotonic interval. Allow 0.01% excess on
                # long calls but retain the tighter bound for a shorter window.
                timed=values[name,"proof",i]
                excess = (int(t1)-int(t0))/1000 - timed
                if not -max(2,timed*1e-5) < excess < max(2,timed*1e-4):
                    raise ValueError(f"{name} 2^{k} rep {i}: UTC minus monotonic time {excess} ms")
    for b,op in expect(kind):
        if op=="quotient":
            assert all(values[b,op,r]<values[b,"proof",r] for r in range(1,count+1))
        elif op=="proof":
            for r in range(count+1):
                if b.startswith("halo"):
                    msg=f"{b} k={k} rep={r} verified "
                elif b=="mega":
                    msg=f"MegaZK verified 2^{k} products on domain 2^{k-4}, rep {r}"
                elif b=="cuzk":
                    msg=f"cuZK 2^{k} rep {r} pairing verified"
                else:
                    msg=f"2^{k} rep {r} verified "
                matching = [line for line in log.splitlines() if msg in line]
                assert len(matching)==1, (b,msg,matching)
                if r and b not in ("cuzk","mega"):
                    ms = float(re.search(r"([\d.]+) ms",matching[0])[1])
                    assert abs(ms-values[b,op,r])<=.000501
            if b in ("flash","flash_native","tensor","sql_first","sql"):
                assert f"2^{k} rejected" in log
            if b in ("flash","halo_gpu_public"):
                assert "rejected wrong public output" in log
            if b=="cuzk":
                assert f"cuZK proof 2^{k} verified" in log
                assert len(re.findall(fr"^points {k} ",log,re.MULTILINE))==count+1
        else:
            if b=="mega":
                marker=f"MegaZK verified 2^{k} {op} against CPU"
            elif b=="cuzk":
                native="quotient" if op=="bare_quotient" else op
                marker=f"cuZK {native} 2^{k} verified"
            elif b=="flash":
                marker=f"FlashProve {op} 2^{k} verified against CPU"
            else:
                marker=f"{b} {op} 2^{k} ... verified"
            assert marker in log,marker


def iso(epoch):
    return datetime.fromtimestamp(float(epoch),timezone.utc).isoformat(timespec="milliseconds")


def verified_rows(job, kind, k, count, log):
    """Read native timing lines and check both coverage and proof evidence."""
    data = []
    for line in (job/"data.csv").read_text(errors="replace").splitlines():
        if line.partition(",")[0] not in LABELS:
            continue
        b,op,size,d,r,t = line.split(",")
        if b=="cuzk" and op=="quotient":
            op="bare_quotient"
        data.append((b,op,int(size),int(d),int(r),float(t)))
    validate(kind,k,count,data,log)
    return data


def collect(build, dest, *, include_checks=False, activity=True):
    samples, runs, evidence, points = [],[],[],[]
    # Memory checks take place before the trial starts. Keep their outcomes
    # separate so skipped sizes cannot be mistaken for prover failures.
    deferred = []
    for reason in sorted(build.glob("*/deferred"), key=lambda f: f.stat().st_mtime):
        job = reason.parent.name
        kind, power = job.split(".", 1)[0].rsplit("-", 1)
        match = re.fullmatch(r"available (\d+) MiB, requested (\d+) MiB", reason.read_text().strip())
        if not match:
            raise ValueError(f"Unrecognized memory check for {job}")
        deferred.append((job, kind, int(power), iso(reason.stat().st_mtime), *match.groups()))
    write(dest/"deferred.csv", ["id","configuration","log2_n","checked_utc",
                                 "gpu_free_mib","minimum_requested_mib"], deferred)
    starts = list(build.glob("*/start"))
    if include_checks:
        starts.extend(build.glob("checks/*/start"))
    for path in sorted(starts,key=lambda f:float(f.read_text().split()[3])):
        job = path.parent
        kind, power, num, start, free, *util = path.read_text().split()
        log = (job/"verify.log").read_text(errors="replace")
        # A resumed MegaZK worker can outlive the shell that records its exit.
        # Its per-trial guard logs release after verification and data teardown.
        # Require the final release and all trial checks below. Keep the exit
        # code blank, and use the actual last release for the interval end.
        released = re.search(rf"^MegaZK GPU lock released k={power} rep={num} unix=([\d.]+)\n?\Z",
                             log, re.MULTILINE)
        if (job/"end").exists():
            code, stop = (job/"end").read_text().split()
        elif (kind == "mega_sync" and released and
              f"MegaZK resuming 2^{power} products from rep {num} with fresh setup" in log and
              f"MegaZK verified 2^{power} products on domain 2^{int(power)-4}, rep {num}\n"
              + released[0] in log):
            code, stop = "", released[1]
            log += "\nResumed worker verified its final proof and released the GPU. Exit code unavailable.\n"
        else:
            print("Unfinished",job.name)
            evidence.append(f"\n[{job.name}] incomplete")
            evidence.extend(log.splitlines())
            runs.append((job.name,kind,power,num,iso(start),"",
                         free if int(free)>0 else "",util[0] if util and int(util[0])>=0 else "",
                         "incomplete",""))
            continue
        k,count = int(power),int(num)
        status = "verified" if code in ("0","") else "excluded"
        if include_checks and job.parent.name == "checks" and status == "verified":
            status = "control"
        runs.append((job.name,kind,k,count,iso(start),iso(stop),
                     free if int(free)>0 else "",util[0] if util and int(util[0])>=0 else "",status,code))
        evidence.append(f"\n[{job.name}] {status}")
        evidence.extend(line for line in log.splitlines() if len(line)<600)
        if status not in ("verified","control"):
            continue
        data = verified_rows(job,kind,k,count,log)
        if kind in ("cuzk","cuzk_split"):
            points.extend(line for line in log.splitlines() if line.startswith("points "))
        samples.extend([b,op,k,2**k,d,2**d,job.name,r,f"{ms:.6f}"] for b,op,k,d,r,ms in data)
    write(dest/"runs.csv",["id","configuration","log2_n","trials_requested","start_utc","end_utc",
                            "gpu_free_before_mib","gpu_util_before_pct","status","exit_code"],runs)
    write(dest/"samples.csv",HEADER+["id","rep","ms"],samples)
    (dest/"verification.log").write_text("\n".join(evidence).strip()+"\n")
    (dest/"cuzk_points.txt").write_text("".join(line+"\n" for line in points))
    if activity:
        shutil.copyfile(build/"activity.csv",dest/"gpu_activity.csv")


def read_samples(src):
    with src.open() as file:
        for rec in csv.DictReader(file):
            k, d = int(rec["log2_n"]),int(rec["log2_domain"])
            assert 2**k==int(rec["n"]) and 2**d==int(rec["domain_size"])
            yield rec.get("id","original"),(rec["backend"],rec["operation"],k,d,int(rec["rep"]),float(rec["ms"]))


def intervals(manifest,logs):
    """Exclude CPU preprocessing when checking that our own GPU use is serial."""
    windows=[]
    for job,row in manifest.items():
        kind=row["configuration"]
        if kind=="halo_cpu":
            continue
        begin,end=(datetime.fromisoformat(row[key]).timestamp() for key in ("start_utc","end_utc"))
        if kind.startswith("mega") and "GPU lock acquired" in logs[job]:
            parts=re.findall(r"GPU lock (acquired|released) k=(\d+) rep=(\d+) unix=([\d.]+)",logs[job])
            assert len(parts)==2*(1+int(row["trials_requested"]))
            for i in range(0,len(parts),2):
                a,b=parts[i:i+2]
                assert a[0]=="acquired" and b[0]=="released" and a[1:3]==b[1:3]
                assert int(a[1]) == int(row["log2_n"]) and int(a[2]) == i//2
                assert begin<=float(a[3])<float(b[3])<=end+0.001
                windows.append((float(a[3]),float(b[3]),job))
        else:
            windows.append((begin,end,job))
    windows.sort()
    for prev,cur in zip(windows,windows[1:]):
        if cur[0]+0.001<prev[1]:
            raise ValueError(f"Concurrent benchmark intervals {prev}, {cur}")
    return windows


def summaries(dest):
    raw = defaultdict(list)
    for name, row in read_samples(dest/"samples.csv"):
        raw[name].append(row)
    with (dest/"runs.csv").open() as file:
        manifest={r["id"]:r for r in csv.DictReader(file) if r["status"]=="verified"}
    assert raw.keys()==manifest.keys()
    logs = dict(re.findall(r"^\[(\S+)\] verified\n(.*?)(?=^\[\S+\] (?:verified|excluded|incomplete)|\Z)",
                           (dest/"verification.log").read_text(),re.MULTILINE|re.DOTALL))
    times=intervals(manifest,logs)
    write(dest/"gpu_intervals.csv",["id","start_utc","end_utc"],
          ([name,iso(a),iso(b)] for a,b,name in times))
    points = (dest/"cuzk_points.txt").read_text().splitlines()
    expected_points=[]
    groups=defaultdict(list)
    by_run=defaultdict(list)
    reduced=set()
    ordinary=set()
    for name,rows in raw.items():
        row=manifest[name]
        k=int(row["log2_n"])
        log=logs[name]
        if row["configuration"] in ("cuzk","cuzk_split"):
            expected_points.extend(s for s in log.splitlines() if s.startswith("points "))
        validate(row["configuration"],k,int(row["trials_requested"]),rows,log)
        for b,op,k,d,r,t in rows:
            key=(b,op,k,d)
            if row["configuration"].endswith(("_compact","_split")):
                reduced.add(key)
            else:
                ordinary.add(key)
            by_run[b,op,k,d,name].append(t)
    assert points==expected_points
    # Never pool procedures with different numbers of transforms or MSMs.
    for (b,op,k,d,name),ts in by_run.items():
        key=(b,op,k,d)
        if key in ordinary and manifest[name]["configuration"].endswith(("_compact","_split")):
            continue
        groups[key].extend(ts)
    stats=lambda ts: [len(ts),*(f"{v:.6f}" for v in (median(ts),min(ts),max(ts)))]
    measures=["trials","median_ms","min_ms","max_ms"]
    write(dest/"run_summary.csv",HEADER+["id"]+measures,
          ([b,op,k,2**k,d,2**d,job]+stats(ts) for (b,op,k,d,job),ts in sorted(by_run.items())))
    write(dest/"summary.csv",HEADER+measures,
          ([b,op,k,2**k,d,2**d]+stats(ts) for (b,op,k,d),ts in sorted(groups.items())))
    print("Validated",sum(map(len,raw.values())),"additional timed calls in",len(raw),"completed runs")
    return ({(b,op,k):ts for (b,op,k,d),ts in groups.items()},
            {(b,op,k) for b,op,k,d in groups
             if (b,op,k,d) in reduced-ordinary or (b=="cuzk" and k>=24 and op=="proof")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect",type=Path,nargs="?",const=HERE/"build/large")
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    dest=args.out/"extended"
    dest.mkdir(exist_ok=True,parents=True)
    if args.collect:
        collect(args.collect,dest)
    extra,reduced=summaries(dest)
    base=defaultdict(list)
    for _,(b,op,k,d,rep,t) in read_samples(args.out/"samples.csv"):
        base[b,op,k].append(t)
    full={**extra,**base} # Keep the original sweep intact when a size was remeasured.
    ks=sorted({k for b,op,k in full})
    write(dest/"medians.csv",["operation","backend"]+[f"2^{k}_ms" for k in ks],
          ([op,b]+[f"{median(full[b,op,k]):.6f}" if (b,op,k) in full else "" for k in ks]
           for op in OPS for b in LABELS if any((b,op,k) in full for k in ks)))
    # Explicitly expose the 2^22 controls used in the right panel.
    write(dest/"large_medians.csv",["operation","backend"]+[f"2^{k}_ms" for k in ks if k>=22],
          ([op,b]+[f"{median(extra.get((b,op,k),full.get((b,op,k)))):.6f}"
                   if (b,op,k) in full else "" for k in ks if k>=22]
           for op in OPS for b in LABELS if any((b,op,k) in full for k in ks if k>=22)))
    # The reciprocal of a median single-proof time is a latency-derived rate.
    # It does not estimate parallel service throughput.
    fields = ["backend","sweep","log2_n","n","trials","median_ms",
              "million_products_per_second","min_ms","max_ms"]
    write(dest/"proof_rates.csv",fields,
          ([b,name,k,2**k,len(ts),f"{median(ts):.6f}",f"{2**k/(1000*median(ts)):.6f}",
            f"{min(ts):.6f}",f"{max(ts):.6f}"]
           for name,group in [("original",base),("extension",extra)]
           for (b,op,k),ts in sorted(group.items()) if op=="proof" and
           not (name=="original" and b=="halo_cpu" and (b,op,k) in extra)))
    from scale_plot import render
    render(full,extra,dest,reduced)


if __name__=="__main__":
    main()
