"""Host-only GPU episode leases shared by all three independent Kit studies."""
from contextlib import contextmanager
import fcntl,json,time,os
from pathlib import Path
from .deployment import GPU_LEASE_ROOT as LEASE_ROOT

# Formal studies retain their one-Kit default. Development concurrency is an
# explicit per-protocol opt-in, with host/VRAM admission checked by its launcher.
MAX_CONCURRENT_KIT = 1
@contextmanager
def episode_lease(gpu, experiment, *, max_concurrent=None):
    slots=MAX_CONCURRENT_KIT if max_concurrent is None else max_concurrent
    if type(slots) is not int or not 1<=slots<=2:raise ValueError('At most two explicitly authorized development Kits')
    if slots>1:
        protocol=json.loads((Path(experiment)/'PROTOCOL.json').read_text())
        if protocol.get('validation_kind')!='development_deployment' or protocol.get('development',{}).get('max_concurrent_kit')!=slots:
            raise ValueError('Concurrent Kits require an explicit development protocol')
    root=LEASE_ROOT/f'gpu{gpu}';root.mkdir(parents=True,exist_ok=True)
    handles=[(root/f'slot{i}.lock').open('a+') for i in range(slots)]
    chosen=None;announced=False
    try:
        while chosen is None:
            if (Path(experiment)/'STOP').exists():
                raise RuntimeError('Stopped while waiting for an episode GPU slot; no model or environment started')
            for handle in handles:
                try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                chosen=handle;break
            if chosen is None:
                if not announced:
                    print(json.dumps({'event':'waiting_gpu_episode_slot','gpu':gpu,'maximum_active':slots,'experiment':str(experiment),'model_calls':0,'simulation_steps':0}),flush=True)
                    announced=True
                time.sleep(.5)
        print(json.dumps({'event':'gpu_episode_slot_acquired','gpu':gpu,'slot':str(chosen.name),'experiment':str(experiment)}),flush=True)
        yield chosen.fileno()
    finally:
        for handle in handles:handle.close()


def seal_kit_lease(fd):
    """Keep the live Kit lock, but do not pass it through exec to crash dialogs."""
    os.set_inheritable(fd,False)
