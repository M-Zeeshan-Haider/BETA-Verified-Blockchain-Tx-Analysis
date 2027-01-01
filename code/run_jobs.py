"""Run experiment jobs in parallel worker processes with per-job logs.
Usage: python run_jobs.py N_PARALLEL "cmd1" "cmd2" ...   (each cmd is 'script.py arg ...')"""
import sys, os, subprocess, time, shlex

LOG = os.environ.get('BETA_LOGS', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'logs'))
os.makedirs(LOG, exist_ok=True)


def main():
    npar = int(sys.argv[1]); jobs = sys.argv[2:]
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.abspath(__file__)), OMP_NUM_THREADS='1')
    running, t0 = [], time.time()
    queue = list(jobs)
    while queue or running:
        while queue and len(running) < npar:
            cmd = queue.pop(0)
            name = cmd.replace(' ', '_').replace('.py', '').replace(':', '_')     # no ":" in Windows file names
            f = open(f'{LOG}/{name}.log', 'w')
            p = subprocess.Popen([sys.executable] + shlex.split(cmd), cwd=os.path.dirname(os.path.abspath(__file__)),
                                 env=env, stdout=f, stderr=subprocess.STDOUT)
            running.append((p, cmd, f, time.time()))
            print(f'[{time.time() - t0:7.1f}s] start {cmd}', flush=True)
        for item in list(running):
            p, cmd, f, ts = item
            if p.poll() is not None:
                f.close(); running.remove(item)
                print(f'[{time.time() - t0:7.1f}s] done  {cmd} rc={p.returncode} ({time.time() - ts:.0f}s)', flush=True)
        time.sleep(1)


if __name__ == '__main__':
    main()
