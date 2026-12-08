"""Resume unfinished ten-type cases, validate them, and build the staged paper."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from itertools import zip_longest
import json
import os
from pathlib import Path
import subprocess
import sys

from ten_type_paper import COMMON_EXCHANGE, CORE, P0, PV_SHARES, REFRESH_DISPATCH, ROOT, STUDY
from ten_type_paper import attachment_path, campaign_lock, cemig, core_path

HERE=Path(__file__).resolve().parent


def execute(name, script, args=(), threads=4):
    logs=STUDY/"logs"
    logs.mkdir(exist_ok=True,parents=True)
    env=os.environ.copy()
    env["MFG_HOUSEHOLD_THREADS"]=str(threads)
    env["PYTHONUTF8"]="1"
    with (logs/(name+".log")).open("a",encoding="utf-8") as stream:
        result=subprocess.run([sys.executable,"-u",str(HERE/script),*args],
            cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} returned {result.returncode}; see {logs/(name+'.log')}")


def stage(method, threads, cases=None):
    script="ten_type_paper.py"
    if cases is None:
        cases=[(P0,25)]+[case for case in CORE if case!=(P0,25)]
        if method=="vpp":
            # This dispatch has a sharp active-set transition. Let the
            # ordinary cases finish while its optional initializer runs.
            difficult=(.10,10)
            cases.remove(difficult)
            cases.append(difficult)
    failures=[]
    for share,pct in cases:
        requested={"core":("mfg","tou","vpp"), "price_taking":("mfg","tou"),
                   "benchmarks":("bess","bmp")}.get(method,(method,))
        pending=[name for name in requested if name in cemig.case_methods(share,pct)
                 and not (core_path(share,pct)/name/"summary.csv").exists()]
        if not pending:
            continue
        name=f"{method}_pv{100*share:g}_uptake{pct}"
        args=[method,"--solar",format(100*share,".16g"),"--pct",str(pct)]
        for attempt in range(2):
            try:
                execute(name,script,args,threads=threads)
            except RuntimeError as error:
                if attempt:
                    failures.append(str(error))
                    print("FAILED",name,flush=True)
            else:
                print("COMPLETE",name,flush=True)
                break
    return failures


def attachments(threads, shares=PV_SHARES[1:]):
    failures=[]
    for share in shares:
        if (attachment_path(share,0).parent/"thresholds.json").exists():
            continue
        name=f"attachment_pv{100*share:g}"
        for attempt in range(2):
            try:
                execute(name,"ten_type_paper.py",["attachment","--solar",str(100*share)],threads)
            except RuntimeError as error:
                if attempt:
                    failures.append(str(error))
                    print("FAILED",name,flush=True)
            else:
                print("COMPLETE",name,flush=True)
                break
    return failures


def status(state, **fields):
    report=dict(state=state,**fields)
    (STUDY/"campaign_status.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


def refresh_case(case, threads):
    failures=stage("core",threads,[case])
    return failures or stage("benchmarks",threads,[case])


def finish(parallel=False):
    if not (STUDY/"calibration_checks.json").exists():
        execute("prepare","ten_type_paper.py",["prepare"])
    status("calculating household policies")
    if not (core_path(P0,25)/"mfg/summary.csv").exists():
        execute("reference_tariff_anchor","ten_type_paper.py",
                ["mfg","--solar",format(100*P0,".16g"),"--pct","25"])
    def household(threads):
        return stage("price_taking",threads)+attachments(threads)
    if REFRESH_DISPATCH:
        priority=(25,100,95,90,75,50,10)
        cases=sorted(CORE,key=lambda c:(c[0]!=P0,priority.index(c[1]) if c[1] in priority else len(priority),c[0],c[1]))
        with ThreadPoolExecutor(max_workers=2 if parallel else 1) as queue:
            jobs=[]
            for index,case in enumerate(cases):
                if index in (2,8,14):
                    share=PV_SHARES[1+(2,8,14).index(index)]
                    jobs.append(queue.submit(attachments,3,[share]))
                jobs.append(queue.submit(refresh_case,case,3 if parallel else 4))
            failures=[failure for job in as_completed(jobs) for failure in job.result()]
    elif parallel and COMMON_EXCHANGE:
        difficult = (.10,10)
        price_cases = sorted(CORE, key=lambda item: (item[0] != P0,item[1] not in (10,25,50,75,100)))
        vpp_cases = [case for case in price_cases if case!=difficult and "vpp" in cemig.case_methods(*case)]
        with ThreadPoolExecutor(max_workers=3) as queue:
            jobs=[queue.submit(attachments,2,[PV_SHARES[1]])]
            for index,(price,vpp) in enumerate(zip_longest(price_cases,vpp_cases)):
                if index in (8,16):
                    jobs.append(queue.submit(attachments,2,[PV_SHARES[2 if index==8 else 3]]))
                if price is not None:
                    jobs.append(queue.submit(stage,"price_taking",2,[price]))
                if vpp is not None:
                    jobs.append(queue.submit(stage,"vpp",2,[vpp]))
            failures=[failure for job in as_completed(jobs) for failure in job.result()]
        failures+=stage("vpp",4,[difficult])
    elif parallel:
        with ThreadPoolExecutor(max_workers=2) as queue:
            mfg_and_tou=queue.submit(household,4)
            vpp=queue.submit(stage,"vpp",2)
            failures=mfg_and_tou.result()+vpp.result()
    else:
        failures=household(5)+stage("vpp",5)
    if failures:
        status("cases require attention",errors=failures)
        raise RuntimeError("Some individual runs did not complete")
    status("validating trajectories and dispatch")
    execute("validation","validate_ten_type_paper.py")
    status("building the manuscript")
    execute("publication","publish_ten_type_paper.py")
    status("verified staged manuscript",publication=str(STUDY/"publication"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parallel",action="store_true")
    args=parser.parse_args()
    STUDY.mkdir(parents=True,exist_ok=True)
    with campaign_lock(STUDY/"finish.lock"):
        finish(args.parallel)
