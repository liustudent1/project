from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


PATTERNS={name:re.compile(pattern,re.IGNORECASE) for name,pattern in {"Warp CUDA error":r"Warp CUDA error","CUDA error":r"CUDA error","cuDeviceGetUuid":r"cuDeviceGetUuid","unsupported architecture":r"unsupported architecture","NaN":r"\bNaN\b","Inf":r"\bInf\b","http://":r"http://","https://":r"https://","omniverse://":r"omniverse://","old_project":r"D:\\arm_project(?:\\|\b)(?!_isaac601_migration)","old_IsaacLab":r"D:\\IsaacLab(?:\\|\b)(?!_3_0_beta2_patch1)","old_isaacsim":r"D:\\isaacsim(?:\\|\b)(?!_6_0_1)","legacy_sensor_as_tcp":r"legacy_sensor_used_for_spray_tcp\s*=\s*true"}.items()}


def _read(path:Path): return json.loads(path.read_text(encoding="utf-8"))
def _write(path:Path,value): path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")


def finalize(output:str|Path,kit_root:str|Path,application_exit_code:int):
    directory=Path(output).resolve(); validation_path=directory/"m72r_validation.json"
    if not validation_path.is_file(): raise ValueError("M7.2R validation output is missing")
    before=set(_read(directory/"kit_logs_before.json").get("kit_logs",[])); root=Path(kit_root); after=set(str(path) for path in root.glob("kit_*.log")) if root.is_dir() else set(); kit_logs=sorted(Path(path) for path in after-before); files=[directory/"stdout.txt",directory/"stderr.txt",*kit_logs]
    hits={name:0 for name in PATTERNS}
    for path in files:
        if path.is_file():
            text=path.read_text(encoding="utf-8",errors="replace")
            for name,pattern in PATTERNS.items(): hits[name]+=len(pattern.findall(text))
    scan={"scanned_files":[str(path) for path in files],"kit_logs":[str(path) for path in kit_logs],"pattern_hit_counts":hits,"status":"PASS" if not any(hits.values()) else "FAIL"}; _write(directory/"error_scan.json",scan)
    closed=int(application_exit_code)==0; _write(directory/"kit_log_reference.json",{"kit_logs":scan["kit_logs"],"application_closed":closed,"application_exit_code":int(application_exit_code)})
    validation=_read(validation_path); validation["checks"]["error_scan"]=scan["status"]=="PASS"; validation["checks"]["application_closed"]=closed; validation["application_closed"]=closed; validation["shell_exit_code"]=int(application_exit_code); validation["status"]="PASS" if all(validation["checks"].values()) else "FAIL"; _write(validation_path,validation); return validation


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--output-dir",required=True); parser.add_argument("--kit-log-root",default=r"D:\isaacsim_6_0_1\kit\logs\Kit\IsaacLab\3.0"); parser.add_argument("--application-exit-code",type=int,required=True); args=parser.parse_args(); result=finalize(args.output_dir,args.kit_log_root,args.application_exit_code); print(f"[M7.2R-FINALIZE] status={result['status']} recommendation={result['recommendation']}"); raise SystemExit(0 if result["status"]=="PASS" else 1)


if __name__=="__main__": main()
