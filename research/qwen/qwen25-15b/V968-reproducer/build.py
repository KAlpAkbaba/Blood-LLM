#!/usr/bin/env python3
"""Rebuild fixed Blood Linux benchmark with existing verified offline inputs."""
import argparse, hashlib, pathlib, subprocess, shutil
P=pathlib.Path
ROOT=P(__file__).resolve().parent
IMAGE="sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def mount(p,target,ro=True):
    return ["--mount",f"type=bind,source={p.resolve()},target={target}"+(",readonly" if ro else "")]
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blood-archive",type=P,required=True)
    ap.add_argument("--llvm-debs",type=P,required=True)
    ap.add_argument("--output",type=P,required=True)
    a=ap.parse_args()
    if sha(a.blood_archive)!="48d8559540831112ae35d5699db990eec5176566eee8e3ac29505fd34e62c1e6":raise ValueError("Blood archive hash mismatch")
    if sha(a.llvm_debs/"SHA256SUMS.txt")!="dc6b5f018587fe6492ed79140c409286091a5db5b7c214bd3131635cc6f7d415":raise ValueError("LLVM manifest hash mismatch")
    if sha(ROOT/"source"/"main.blood")!="f605a4efdfdfa7c0bddc55e327424a0cfe4780e6a78dd2b8de000ed350b0a7b5":raise ValueError("source hash mismatch")
    if sha(ROOT/"source"/"package.blood")!="83e43e7e4fd1d010f3e429bf8e5513ccdd19ddc7c8d083e98bdc8fdba762053d":raise ValueError("package hash mismatch")
    listed={}
    for line in (a.llvm_debs/"SHA256SUMS.txt").read_text().splitlines():
        digest,name=line.split("  ",1)
        if not name.startswith("/out/") or not name.endswith(".deb"):raise ValueError("unexpected manifest entry")
        basename=name.removeprefix("/out/")
        if P(basename).name!=basename or basename in listed:raise ValueError("invalid manifest name")
        listed[basename]=digest
    actual={p.name for p in a.llvm_debs.glob("*.deb") if p.is_file()}
    if actual!=set(listed):raise ValueError("extra or missing LLVM packages")
    for name,digest in listed.items():
        if sha(a.llvm_debs/name)!=digest:raise ValueError(f"package digest mismatch {name}")
    if shutil.disk_usage(a.output.parent).free<2*1024**3:raise RuntimeError("output disk reserve")
    a.output.mkdir(exist_ok=False)
    script="""set -eu
cd /debs
sed 's|  /out/|  /debs/|' SHA256SUMS.txt | sha256sum -c - >/dev/null
DEBIAN_FRONTEND=noninteractive dpkg --unpack /debs/*.deb >/tmp/llvm-build.log
DEBIAN_FRONTEND=noninteractive dpkg --configure -a >>/tmp/llvm-build.log
ln -s /usr/bin/clang-19 /usr/local/bin/clang
ln -s /usr/bin/ld.lld-19 /usr/local/bin/ld.lld
mkdir /tmp/blood /tmp/work
tar -xzf /blood.tar.gz -C /tmp/blood
cp /source/main.blood /source/package.blood /tmp/work/
cd /tmp/work
/tmp/blood/blood check --offline
/tmp/blood/blood build aktivra.main --release --opt 3 --offline -o /tmp/work/model
test -x /tmp/work/model
cp /tmp/work/model /out/model-linux
sha256sum /out/model-linux
"""
    command=["docker","run","--rm","--pull=never","--network","none","--cap-drop","ALL","--cap-add","CHOWN","--cap-add","DAC_OVERRIDE","--cap-add","FOWNER","--cap-add","SETUID","--cap-add","SETGID","--security-opt","no-new-privileges","--memory","3g","--pids-limit","128","--cpus","2","--tmpfs","/tmp:rw,exec,nosuid,nodev,size=1500m,mode=1777","--env","BLOOD_JOBS=2","--env","BLOOD_TOOLCHAIN=local"]
    command+=mount(a.blood_archive,"/blood.tar.gz")+mount(a.llvm_debs,"/debs")+mount(ROOT/"source","/source")+mount(a.output,"/out",False)
    command+=["--entrypoint","/bin/sh",IMAGE,"-c",script]
    subprocess.run(command,check=True)
    if sha(a.output/"model-linux")!="f820f7e38dc01991ebc7152f9683297138fb86bb750b6892e86025542f6354c6":raise RuntimeError("rebuilt output digest differs")
    print("rebuild matches original binary exactly")
if __name__=="__main__":main()

