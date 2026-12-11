"""Resume postprocessing after accuracy completion; no settings are selected."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_report_completion import save,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['run','output','inputs','data-root','upstream','dinov2','weights','extensions-run','accuracy-pid']:
        p.add_argument('--'+n,type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    state=args.output/'status.json'
    def record(stage,**kwargs):
        save(state,dict(stage=stage,updated_at_utc=datetime.now(timezone.utc).isoformat(),**kwargs))
    stage='waiting_accuracy'
    record(stage)
    try:
        while not (args.run/'status.json').exists():
            pid=int(args.accuracy_pid.read_text().strip())
            try:os.kill(pid,0)
            except ProcessLookupError:raise RuntimeError('Accuracy process ended without completion; inspect full.log')
            time.sleep(30)
        status=json.loads((args.run/'status.json').read_text())
        if status['status']!='completed' or status['configurations']!=72 or status['method_results']!=720 or status['smoke']:
            raise ValueError('Incomplete accuracy matrix')
        common=['--data-root',str(args.data_root),'--upstream',str(args.upstream),
                '--dinov2',str(args.dinov2),'--weights',str(args.weights)]
        commands=[('statistics','summarize_report_completion.py',['--run',str(args.run),'--inputs',str(args.inputs),
                    '--output',str(args.output/'statistics')]),
                  ('efficiency','benchmark_report_final.py',common+['--output',str(args.output/'efficiency')]),
                  ('qualitative','render_report_cases.py',common+['--run',str(args.run),'--extensions-run',str(args.extensions_run),
                    '--output',str(args.output/'qualitative')])]
        for stage,script,argv in commands:
            target=args.output/stage
            # Statistics uses its descriptive directory name above.
            if (target/'status.json').exists() and json.loads((target/'status.json').read_text())['status']=='completed':continue
            record(stage,script_sha256=digest(ROOT/'scripts'/script))
            print('STAGE',stage,flush=True)
            with (args.output/(stage+'.log')).open('a') as log:
                subprocess.run([sys.executable,'-u',str(ROOT/'scripts'/script),*argv],stdout=log,stderr=subprocess.STDOUT,check=True)
        record('completed',accuracy_configurations=72,method_results=720,
               note='final settings unchanged; statistics, efficiency, cases and actual CLI completed')
        print('ALL_REPORT_EXPERIMENTS_COMPLETED',flush=True)
    except Exception as error:
        record('failed',failed_stage=stage,error=str(error));raise


if __name__=='__main__':main()
