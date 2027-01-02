"""Use an idle CUDA device under the shared per-device lock."""
import os,sys,fcntl,uuid,subprocess,signal,time
from idle_run import devices, vacant, owned
from freeze import CACHE

g=int(sys.argv[1])
lock=(CACHE.parent/f'replay-gpu-{g}.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
assert vacant(devices()[g]),g
tag=uuid.uuid4().hex
p=subprocess.Popen(sys.argv[2:],start_new_session=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),REPLAY_GPU_RUN=tag))
print('child',p.pid,'gpu',g,flush=True)
try:
    while p.poll() is None:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try: others=devices()[g][2]
            except subprocess.SubprocessError: continue
            if any(not owned(pid,p.pid,tag) for pid in others):
                print("device conflict; releasing this job",flush=True)
                break
finally:
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGKILL)
        p.wait()
sys.exit(p.returncode)
