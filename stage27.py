"""Stage 27B in anonymous RAM-backed files, automatically released at exit."""
import os,hashlib,json,time,subprocess,sys,concurrent.futures
from pathlib import Path
root=Path("models/Qwen3.5-27B")
root.mkdir(exist_ok=True)
started=time.time()
def stage(x):
    name=x["Name"]
    assert name==Path(name).name
    p=root/name
    if p.is_symlink() and not p.exists(): p.unlink()
    assert not p.exists()
    fd=os.memfd_create(name)
    for attempt in range(3):
        os.ftruncate(fd,0)
        os.lseek(fd,0,0)
        rc=subprocess.call(["curl","-fsSL","--max-time","600","https://modelscope.cn/models/Qwen/Qwen3.5-27B/resolve/master/"+name],stdout=fd)
        if not rc and os.fstat(fd).st_size==x["Size"]:
            os.lseek(fd,0,0)
            with os.fdopen(fd,"rb",closefd=False) as f:
                if hashlib.file_digest(f,"sha256").hexdigest()==x["Sha256"]:
                    os.lseek(fd,0,0)
                    p.symlink_to(f"/proc/{os.getpid()}/fd/{fd}")
                    print(name,"OK",flush=True)
                    return
    raise ValueError(name)
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    list(pool.map(stage,json.load(open('files27'))['Data']['Files'][3:]))
print("READY",flush=True)
for i in range(1800):
    if Path('release27').exists() and Path('release27').stat().st_mtime >= started:break
    time.sleep(1)
